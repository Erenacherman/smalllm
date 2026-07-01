# ==============================================================================
# File: trainer.py
# Purpose: Define the Trainer class containing the training execution loop.
# Why this file exists: To isolate the background training thread logic from Flask
#                      routing APIs and write progress states to training logs.
# How it communicates with other files:
#   - Imported by backend/app.py.
#   - Integrates with models/model.py and dataset/dataset.py.
# ==============================================================================

import os
import sys
import time
import math
import torch
import torch.nn as nn
import torch.optim as optim

# Setup pathing to load sibling directories
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset.dataset import TextDataset, DataLoader
from models.model import LanguageModel
from backend.logger import training_logger, log_error

class Trainer:
    """
    Manages model training execution, metric updates, checkpoint saves,
    and handles graceful stop requests.
    """
    def __init__(self, model_state_ref, training_state_ref, checkpoint_dir: str):
        self.model_state = model_state_ref
        self.training_state = training_state_ref
        self.checkpoint_dir = checkpoint_dir
        
    def log_message(self, msg: str):
        """Write messages to training log file and status list."""
        timestamp = time.strftime("%H:%M:%S")
        log_line = f"[{timestamp}] {msg}"
        self.training_state["logs"].append(log_line)
        training_logger.info(msg)
        print(log_line)

    def train(self, corpus_text: str, epochs: int, lr: float, batch_size: int, 
              embed_dim: int, context_len: int, num_layers: int, num_heads: int):
        """
        Execute the training thread loop over the dataset.
        """
        try:
            # 1. Reset metrics and logs
            self.training_state["is_training"] = True
            self.training_state["current_epoch"] = 0
            self.training_state["total_epochs"] = epochs
            self.training_state["progress_percent"] = 0
            self.training_state["loss_history"] = []
            self.training_state["stop_requested"] = False
            self.training_state["perplexity"] = 0.0
            self.training_state["current_loss"] = 0.0
            self.training_state["logs"] = []
            
            tokenizer = self.model_state["tokenizer"]
            token_ids = tokenizer.encode(corpus_text)
            
            # Validation checks
            if len(token_ids) <= context_len:
                raise ValueError(
                    f"Corpus size ({len(token_ids)} tokens) is too small "
                    f"for context window ({context_len} tokens). Add more documents."
                )
                
            self.log_message(f"Preparing dataset. Total tokens: {len(token_ids)}")
            
            # 2. Build dataset and dataloader
            dataset = TextDataset(token_ids, context_len)
            dataloader = DataLoader(dataset, batch_size, shuffle=True)
            
            # Ensure there is at least one batch
            if len(dataloader.dataset) < batch_size:
                raise ValueError(
                    f"Dataset contains {len(dataloader.dataset)} samples, "
                    f"which is less than batch size {batch_size}. Decrease batch size or context window."
                )
                
            self.log_message("Dataset created successfully.")
            
            # 3. Instantiate model
            device = self.model_state["device"]
            self.log_message(f"Initializing model on {device}...")
            
            model = LanguageModel(
                vocab_size=len(tokenizer.vocab),
                context_length=context_len,
                dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers
            ).to(device)
            
            # Update global state configurations
            self.model_state["model"] = model
            self.model_state["context_len"] = context_len
            self.model_state["embed_dim"] = embed_dim
            self.model_state["num_layers"] = num_layers
            self.model_state["num_heads"] = num_heads
            self.model_state["vocab_size"] = len(tokenizer.vocab)
            
            optimizer = optim.Adam(model.parameters(), lr=lr)
            loss_fn = nn.CrossEntropyLoss()
            
            self.log_message("Beginning optimization loops...")
            
            start_time = time.time()
            for epoch in range(1, epochs + 1):
                if self.training_state["stop_requested"]:
                    self.log_message("Training cancellation triggered by user.")
                    break
                    
                model.train()
                epoch_loss = 0.0
                steps = 0
                
                for x, y in dataloader:
                    if self.training_state["stop_requested"]:
                        break
                        
                    x, y = x.to(device), y.to(device)
                    
                    optimizer.zero_grad()
                    logits, loss = model(x, y)
                    
                    loss.backward()
                    # Apply gradient clipping to stabilize training
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    steps += 1
                    
                avg_loss = epoch_loss / steps
                perplexity = math.exp(avg_loss) if avg_loss < 30 else float('inf')
                
                # Update metrics dictionary
                self.training_state["current_epoch"] = epoch
                self.training_state["current_loss"] = avg_loss
                self.training_state["perplexity"] = perplexity
                self.training_state["loss_history"].append(avg_loss)
                self.training_state["progress_percent"] = int((epoch / epochs) * 100)
                
                elapsed = time.time() - start_time
                self.log_message(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | Perplexity: {perplexity:.2f} | Time: {elapsed:.1f}s")
                
                # Checkpoint saving automatically on epoch intervals or completion
                if epoch == epochs and not self.training_state["stop_requested"]:
                    self.save_final_checkpoint(model, optimizer, epoch, avg_loss, tokenizer.vocab)
                    
                # Short yield
                time.sleep(0.01)
                
        except Exception as e:
            self.log_message(f"TRAINING INTERRUPTED: {str(e)}")
            log_error("Exception occurred inside background training thread", e)
        finally:
            self.training_state["is_training"] = False

    def save_final_checkpoint(self, model, optimizer, epoch: int, loss: float, vocab: list[str]):
        """Save a complete, standardized training checkpoint file."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        filepath = os.path.join(self.checkpoint_dir, "completed_model.pt")
        try:
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch,
                "loss": loss,
                "vocab": vocab,
                "hyperparams": {
                    "dim": self.model_state["embed_dim"],
                    "context_len": self.model_state["context_len"],
                    "num_layers": self.model_state["num_layers"],
                    "num_heads": self.model_state["num_heads"]
                },
                "dataset_name": self.model_state.get("active_dataset", "Unknown"),
                "timestamp": time.time()
            }, filepath)
            
            # Update loaded indicators in state memory
            self.model_state["active_model_name"] = "completed_model.pt"
            self.model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            
            self.log_message("Saved completed checkpoint to 'completed_model.pt'.")
        except Exception as e:
            log_error("Failed to write final model checkpoint", e)
            self.log_message(f"Checkpoint save error: {str(e)}")
