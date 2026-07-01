# ==============================================================================
# File: app.py
# Purpose: Core web API server implementing endpoint routers and storage loops.
# Why this file exists: To serve as the web backend of the SLM Studio,
#                      maintaining persistence across sessions, validating configurations,
#                      handling background training states, and serving API routes.
# How it communicates with other files:
#   - Imports backend/logger.py to write log records.
#   - Imports tokenizer/tokenizer.py to map characters.
#   - Imports dataset/parsers.py to extract raw text from documents.
#   - Imports models/model.py to initialize and infer from weights.
#   - Imports training/trainer.py to run background training runs.
# ==============================================================================

import os
import sys
import json
import time
import threading
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, send_from_directory

# Setup paths to import from sibling directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from backend.logger import app_logger, upload_logger, inference_logger, log_error
from tokenizer.tokenizer import Tokenizer
from dataset.parsers import parse_document
from models.model import LanguageModel
from training.trainer import Trainer

app = Flask(__name__, static_folder='../frontend/static')

# Set up storage and upload paths
STORAGE_DIR = os.path.join(BASE_DIR, 'storage')
UPLOADED_FILES_DIR = os.path.join(STORAGE_DIR, 'uploaded_files')
CHECKPOINT_DIR = os.path.join(STORAGE_DIR, 'checkpoints')

os.makedirs(UPLOADED_FILES_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

CORPUS_PATH = os.path.join(STORAGE_DIR, 'corpus.txt')
METADATA_PATH = os.path.join(STORAGE_DIR, 'metadata.json')
VOCAB_PATH = os.path.join(STORAGE_DIR, 'tokenizer_vocab.json')
CHAT_HISTORY_PATH = os.path.join(STORAGE_DIR, 'chat_history.json')

# Global thread-safe state lockers
state_lock = threading.Lock()

# Initial database files
if not os.path.exists(CORPUS_PATH):
    with open(CORPUS_PATH, 'w', encoding='utf-8') as f:
        f.write("small language models are fun to build from scratch. they run fast locally.")

# In-memory states synchronized with files
metadata = {
    "uploaded_files": [],
    "config": {
        "epochs": 20,
        "lr": 0.005,
        "batch_size": 16,
        "embed_dim": 128,
        "context_len": 64,
        "num_layers": 3,
        "num_heads": 4
    }
}

training_state = {
    "is_training": False,
    "current_epoch": 0,
    "total_epochs": 0,
    "progress_percent": 0,
    "current_loss": 0.0,
    "perplexity": 0.0,
    "loss_history": [],
    "logs": [],
    "stop_requested": False
}

model_state = {
    "model": None,
    "tokenizer": None,
    "context_len": 64,
    "embed_dim": 128,
    "num_layers": 3,
    "num_heads": 4,
    "vocab_size": 0,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "active_model_name": "Base Model (Initial)",
    "active_dataset": "Default Seed Corpus",
    "active_date": "N/A"
}

# --------------------------------------------------------------------------
# State Persistence Helpers
# --------------------------------------------------------------------------
def save_metadata():
    """Save upload metadata and configuration states to disk."""
    with state_lock:
        try:
            with open(METADATA_PATH, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log_error("Failed to write metadata.json", e)

def load_metadata():
    """Load metadata state from disk or initialize defaults."""
    global metadata
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
        except Exception as e:
            log_error("Failed to load metadata.json, creating defaults", e)
            save_metadata()
    else:
        save_metadata()

def save_chat_history(chat_list):
    """Write conversation log lists to disk."""
    try:
        with open(CHAT_HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(chat_list, f, ensure_ascii=False, indent=2)
    except Exception as e:
        log_error("Failed to write chat history", e)

def load_chat_history() -> list:
    """Load conversation history from disk."""
    if os.path.exists(CHAT_HISTORY_PATH):
        try:
            with open(CHAT_HISTORY_PATH, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            log_error("Failed to load chat history", e)
            return []
    return []

# Initialize state on server startup
load_metadata()
model_state["tokenizer"] = Tokenizer(VOCAB_PATH, initial_text="small language models are fun to build from scratch.")
model_state["vocab_size"] = len(model_state["tokenizer"].vocab)

# Instantiate background runner
trainer = Trainer(model_state, training_state, CHECKPOINT_DIR)

# --------------------------------------------------------------------------
# API Response standard decorator
# --------------------------------------------------------------------------
def api_response(status_code=200, status="success", message="", data=None, error=None):
    return jsonify({
        "status": status,
        "message": message,
        "data": data,
        "error": error
    }), status_code

# --------------------------------------------------------------------------
# API Endpoints
# --------------------------------------------------------------------------
@app.route('/')
def serve_index():
    app_logger.info("Serving main index page.")
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/upload', methods=['POST'])
def handle_upload():
    """Ingest uploaded document, parse text, and rebuild vocabulary incrementally."""
    if 'file' not in request.files:
        upload_logger.warning("Upload API called without file part")
        return api_response(400, "error", "No file found in request parameters.")
        
    file = request.files['file']
    if file.filename == '':
        return api_response(400, "error", "Filename is empty.")

    append_mode = request.form.get("append", "false").lower() == "true"
    
    # Save original document permanently in storage/uploaded_files/
    save_path = os.path.join(UPLOADED_FILES_DIR, file.filename)
    file.save(save_path)
    upload_logger.info(f"Saved uploaded document: {file.filename} ({os.path.getsize(save_path)} bytes)")
    
    try:
        # Extract text via parsers
        extracted_text = parse_document(save_path)
        
        if not append_mode:
            # Overwrite database corpus with ONLY the new text
            with open(CORPUS_PATH, 'w', encoding='utf-8') as f:
                f.write(extracted_text)
            
            # Delete other files in storage/uploaded_files/
            for f_meta in metadata["uploaded_files"]:
                old_path = os.path.join(UPLOADED_FILES_DIR, f_meta["filename"])
                if os.path.exists(old_path) and f_meta["filename"] != file.filename:
                    try:
                        os.remove(old_path)
                    except Exception as e:
                        log_error(f"Failed to delete old file in replace mode: {f_meta['filename']}", e)
            
            # Reset file metadata tracking list to empty (we will append the new one below)
            metadata["uploaded_files"] = []
            
            # Rebuild vocabulary from scratch for tokenizer
            model_state["tokenizer"].build_vocab(extracted_text)
            model_state["vocab_size"] = len(model_state["tokenizer"].vocab)
            
            # Clear old active trained model and logs since vocab structure changed
            model_state["model"] = None
            model_state["active_model_name"] = "None Loaded (Fresh Corpus)"
            model_state["active_dataset"] = file.filename
            model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            
            # Clear chat logs
            save_chat_history([])
            
            # Clear training metrics
            training_state["current_epoch"] = 0
            training_state["current_loss"] = 0.0
            training_state["perplexity"] = 0.0
            training_state["progress_percent"] = 0
            training_state["loss_history"] = []
            training_state["logs"] = []
            
            is_updated = True
        else:
            # Append to database corpus
            with open(CORPUS_PATH, 'a', encoding='utf-8') as f:
                f.write("\n" + extracted_text)
                
            # Update tokenizer vocabulary incrementally (bypasses full rebuild)
            is_updated = model_state["tokenizer"].update_vocab(extracted_text)
            model_state["vocab_size"] = len(model_state["tokenizer"].vocab)
            
            # Reset active model since vocabulary expanded
            model_state["model"] = None
            model_state["active_model_name"] = "None Loaded (Corpus Updated)"
            
        # Add metadata element
        file_meta = {
            "filename": file.filename,
            "size": os.path.getsize(save_path),
            "char_count": len(extracted_text),
            "timestamp": time.time()
        }
        metadata["uploaded_files"].append(file_meta)
        save_metadata()
        
        # Update active dataset listing
        model_state["active_dataset"] = ", ".join([f["filename"] for f in metadata["uploaded_files"]])
        model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        upload_logger.info(f"Successfully processed upload '{file.filename}'. Vocab updated: {is_updated}")
        return api_response(200, "success", f"File '{file.filename}' processed successfully.", {
            "filename": file.filename,
            "char_count": len(extracted_text),
            "vocab_size": model_state["vocab_size"]
        })
    except Exception as e:
        log_error(f"Failed processing uploaded file: {file.filename}", e)
        if os.path.exists(save_path):
            os.remove(save_path)
        return api_response(500, "error", "Failed to parse document.", error=str(e))

@app.route('/api/uploaded_files', methods=['GET'])
def list_uploaded_files():
    """Retrieve list of all uploaded documents tracking stats."""
    return api_response(200, "success", data={"files": metadata["uploaded_files"]})

@app.route('/api/uploaded_files/delete', methods=['POST'])
def delete_uploaded_file():
    """Delete a document, purge it from storage, and rebuild the corpus cleanly."""
    data = request.json or {}
    filename = data.get("filename", "")
    if not filename:
        return api_response(400, "error", "No filename specified.")
        
    filepath = os.path.join(UPLOADED_FILES_DIR, filename)
    
    try:
        # Delete original file
        if os.path.exists(filepath):
            os.remove(filepath)
            
        # Remove from metadata list
        metadata["uploaded_files"] = [f for f in metadata["uploaded_files"] if f["filename"] != filename]
        save_metadata()
        
        # Rebuild corpus.txt from all remaining files
        initial_text = "small language models are fun to build from scratch. they run fast locally."
        rebuilt_corpus = initial_text
        
        for file_meta in metadata["uploaded_files"]:
            path = os.path.join(UPLOADED_FILES_DIR, file_meta["filename"])
            if os.path.exists(path):
                rebuilt_corpus += "\n" + parse_document(path)
                
        with open(CORPUS_PATH, 'w', encoding='utf-8') as f:
            f.write(rebuilt_corpus)
            
        # Rebuild tokenizer vocabulary
        model_state["tokenizer"].build_vocab(rebuilt_corpus)
        model_state["vocab_size"] = len(model_state["tokenizer"].vocab)
        
        # Reset model state
        model_state["model"] = None
        model_state["active_model_name"] = "None Loaded (Corpus Updated)"
        model_state["active_dataset"] = ", ".join([f["filename"] for f in metadata["uploaded_files"]]) if metadata["uploaded_files"] else "Default Seed Corpus"
        model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        upload_logger.info(f"Successfully deleted document '{filename}' and rebuilt corpus/vocab.")
        return api_response(200, "success", f"Document '{filename}' successfully deleted.")
    except Exception as e:
        log_error(f"Failed deleting uploaded file: {filename}", e)
        return api_response(500, "error", "Failed deleting document.", error=str(e))

@app.route('/api/dataset', methods=['GET'])
def get_dataset():
    """Retrieve dataset statistics and encoding previews."""
    try:
        with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
            full_text = f.read()
        
        snippet = full_text[:1000]
        tokenized_ids = model_state["tokenizer"].encode(snippet)
        
        return api_response(200, "success", data={
            "total_chars": len(full_text),
            "vocab_size": model_state["vocab_size"],
            "snippet": snippet,
            "tokenized_ids": tokenized_ids[:100]
        })
    except Exception as e:
        return api_response(500, "error", "Failed reading corpus.", error=str(e))

@app.route('/api/vocab', methods=['GET'])
def get_vocab():
    """Retrieve complete vocabulary layout."""
    return api_response(200, "success", data={"vocab": model_state["tokenizer"].vocab})

@app.route('/api/train', methods=['POST'])
def start_training():
    """Trigger background training thread runner."""
    if training_state["is_training"]:
        return api_response(400, "error", "Training is already in progress.")
        
    data = request.json or {}
    epochs = int(data.get("epochs", 10))
    lr = float(data.get("lr", 0.005))
    batch_size = int(data.get("batch_size", 16))
    embed_dim = int(data.get("embed_dim", 128))
    context_len = int(data.get("context_len", 64))
    num_layers = int(data.get("num_layers", 3))
    num_heads = int(data.get("num_heads", 4))
    
    # Save training configuration parameters
    metadata["config"] = {
        "epochs": epochs,
        "lr": lr,
        "batch_size": batch_size,
        "embed_dim": embed_dim,
        "context_len": context_len,
        "num_layers": num_layers,
        "num_heads": num_heads
    }
    save_metadata()
    
    # Read corpus
    with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
        corpus_text = f.read()
        
    # Update in-memory loaded details
    model_state["active_dataset"] = ", ".join([f["filename"] for f in metadata["uploaded_files"]]) if metadata["uploaded_files"] else "Default Seed Corpus"
    model_state["active_model_name"] = "Training... (completed_model.pt)"
    model_state["active_date"] = "N/A"
    
    # Start thread
    t = threading.Thread(target=trainer.train, args=(
        corpus_text, epochs, lr, batch_size, embed_dim, context_len, num_layers, num_heads
    ))
    t.start()
    
    app_logger.info("Background training thread launched successfully.")
    return api_response(200, "success", "Model training started.")

@app.route('/api/train/stop', methods=['POST'])
def stop_training():
    """Signal training thread to halt execution."""
    if not training_state["is_training"]:
        return api_response(400, "error", "Training is not running.")
    training_state["stop_requested"] = True
    return api_response(200, "success", "Model training stop requested.")

@app.route('/api/status', methods=['GET'])
def get_status():
    """Retrieve active training metrics and logs."""
    return api_response(200, "success", data={
        "is_training": training_state["is_training"],
        "current_epoch": training_state["current_epoch"],
        "total_epochs": training_state["total_epochs"],
        "progress_percent": training_state["progress_percent"],
        "current_loss": training_state["current_loss"],
        "perplexity": training_state["perplexity"],
        "logs": training_state["logs"][-30:],
        "config": metadata["config"],
        "active_model_name": model_state.get("active_model_name", "Base Model (Initial)"),
        "active_dataset": model_state.get("active_dataset", "Default Seed Corpus"),
        "active_date": model_state.get("active_date", "N/A")
    })

@app.route('/api/loss_history', methods=['GET'])
def get_loss_history():
    """Retrieve historical list of training losses."""
    return api_response(200, "success", data={"loss_history": training_state["loss_history"]})

@app.route('/api/chat', methods=['POST'])
def handle_chat():
    """Process prompt, generate tokens autoregressively, and save chat logs."""
    if model_state["model"] is None:
        return api_response(400, "error", "No active model has been trained or loaded.")
        
    data = request.json or {}
    prompt = data.get("prompt", "")
    max_new_tokens = int(data.get("max_new_tokens", 100))
    temperature = float(data.get("temperature", 1.0))
    top_k = int(data.get("top_k", 0))
    top_p = float(data.get("top_p", 0.0))
    
    tokenizer = model_state["tokenizer"]
    model = model_state["model"]
    device = model_state["device"]
    
    model.eval()
    
    # Clean prompt
    if not prompt:
        prompt = " "
        
    try:
        encoded = tokenizer.encode(prompt)
        input_tensor = torch.tensor([encoded], dtype=torch.long, device=device)
        
        output_ids = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        
        generated_text = tokenizer.decode(output_ids.tolist())
        response = generated_text[len(prompt):]
        
        # Save logs
        inference_logger.info(f"Prompt: '{prompt}' | Response: '{response}'")
        
        # Persist conversation turn
        chat_list = load_chat_history()
        chat_list.append({"role": "user", "content": prompt, "timestamp": time.time()})
        chat_list.append({"role": "ai", "content": response, "timestamp": time.time()})
        save_chat_history(chat_list)
        
        return api_response(200, "success", data={
            "prompt": prompt,
            "generated_text": generated_text,
            "response": response
        })
    except Exception as e:
        log_error("Inference generation failed", e)
        return api_response(500, "error", "Failed to generate text response.", error=str(e))

@app.route('/api/chat/history', methods=['GET'])
def get_chat_history():
    """Retrieve saved conversations."""
    return api_response(200, "success", data={"history": load_chat_history()})

@app.route('/api/chat/clear', methods=['POST'])
def clear_chat():
    """Purge saved conversations from disk."""
    save_chat_history([])
    return api_response(200, "success", "Conversation history cleared.")

@app.route('/api/models', methods=['GET'])
def list_models():
    """List all available saved checkpoint files with metadata."""
    model_list = []
    files = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pt')]
    for file in files:
        filepath = os.path.join(CHECKPOINT_DIR, file)
        try:
            checkpoint = torch.load(filepath, map_location="cpu")
            h = checkpoint.get("hyperparams", {})
            meta = {
                "filename": file,
                "epoch": checkpoint.get("epoch", "N/A"),
                "loss": checkpoint.get("loss", "N/A"),
                "vocab_size": len(checkpoint.get("vocab", [])),
                "timestamp": checkpoint.get("timestamp", os.path.getmtime(filepath)),
                "dataset_name": checkpoint.get("dataset_name", "Unknown"),
                "hyperparams": h
            }
            model_list.append(meta)
        except Exception as e:
            log_error(f"Failed to read checkpoint metadata for {file}", e)
            model_list.append({
                "filename": file,
                "epoch": "N/A",
                "loss": "Error",
                "vocab_size": 0,
                "timestamp": os.path.getmtime(filepath),
                "dataset_name": "Unknown",
                "hyperparams": {}
            })
    # Sort models by timestamp descending
    model_list.sort(key=lambda x: x["timestamp"], reverse=True)
    return api_response(200, "success", data={"models": model_list})

@app.route('/api/models/load', methods=['POST'])
def load_checkpoint():
    """Load model weight parameters and vocabulary details from checkpoint file."""
    data = request.json or {}
    filename = data.get("filename", "")
    if not filename:
        return api_response(400, "error", "No filename provided.")
        
    filepath = os.path.join(CHECKPOINT_DIR, filename)
    if not os.path.exists(filepath):
        return api_response(404, "error", "Checkpoint file not found.")
        
    try:
        # Load file
        checkpoint = torch.load(filepath, map_location="cpu")
        h = checkpoint["hyperparams"]
        
        # Restore vocabulary tokenizer
        model_state["tokenizer"] = Tokenizer(VOCAB_PATH)
        model_state["tokenizer"].vocab = checkpoint["vocab"]
        model_state["tokenizer"]._build_maps()
        model_state["tokenizer"].save_vocab()
        model_state["vocab_size"] = len(checkpoint["vocab"])
        
        device = model_state["device"]
        model = LanguageModel(
            vocab_size=model_state["vocab_size"],
            context_length=h["context_len"],
            dim=h["dim"],
            num_heads=h["num_heads"],
            num_layers=h["num_layers"]
        ).to(device)
        
        model.load_state_dict(checkpoint["model_state_dict"])
        model_state["model"] = model
        
        # Load hyperparams back to in-memory configurations
        model_state["context_len"] = h["context_len"]
        model_state["embed_dim"] = h["dim"]
        model_state["num_layers"] = h["num_layers"]
        model_state["num_heads"] = h["num_heads"]
        
        # Update active model details
        model_state["active_model_name"] = filename
        model_state["active_dataset"] = checkpoint.get("dataset_name", "Unknown")
        model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(checkpoint.get("timestamp", time.time())))
        
        app_logger.info(f"Loaded model checkpoint '{filename}' successfully.")
        return api_response(200, "success", f"Loaded checkpoint '{filename}' successfully.")
    except Exception as e:
        log_error(f"Failed to load checkpoint file: {filename}", e)
        return api_response(500, "error", f"Failed loading weights.", error=str(e))

@app.route('/api/models/save', methods=['POST'])
def save_checkpoint():
    """Save current model weight parameters and configurations to a named checkpoint."""
    if model_state["model"] is None:
        return api_response(400, "error", "No active model is loaded to save.")
        
    data = request.json or {}
    filename = data.get("filename", "")
    if not filename:
        return api_response(400, "error", "Filename not specified.")
        
    if not filename.endswith('.pt'):
        filename += '.pt'
        
    filepath = os.path.join(CHECKPOINT_DIR, filename)
    try:
        torch.save({
            "model_state_dict": model_state["model"].state_dict(),
            "vocab": model_state["tokenizer"].vocab,
            "hyperparams": {
                "dim": model_state["embed_dim"],
                "context_len": model_state["context_len"],
                "num_layers": model_state["num_layers"],
                "num_heads": model_state["num_heads"]
            },
            "dataset_name": model_state.get("active_dataset", "Unknown"),
            "timestamp": time.time(),
            "epoch": training_state.get("current_epoch", "Manual"),
            "loss": training_state.get("current_loss", "Manual")
        }, filepath)
        app_logger.info(f"Weights manually saved to checkpoint file '{filename}'.")
        return api_response(200, "success", f"Model successfully saved as '{filename}'.")
    except Exception as e:
        log_error(f"Failed saving checkpoint to: {filename}", e)
        return api_response(500, "error", "Failed saving model weights.", error=str(e))

@app.route('/api/models/delete', methods=['POST'])
def delete_checkpoint():
    """Delete a saved checkpoint file."""
    data = request.json or {}
    filename = data.get("filename", "")
    if not filename:
        return api_response(400, "error", "No filename specified.")
        
    filepath = os.path.join(CHECKPOINT_DIR, filename)
    try:
        if os.path.exists(filepath):
            os.remove(filepath)
            app_logger.info(f"Checkpoint file '{filename}' deleted successfully.")
            return api_response(200, "success", f"Checkpoint '{filename}' deleted.")
        return api_response(404, "error", "File not found.")
    except Exception as e:
        log_error(f"Failed deleting checkpoint: {filename}", e)
        return api_response(500, "error", "Failed deleting file.", error=str(e))

@app.route('/api/models/rename', methods=['POST'])
def rename_checkpoint():
    """Rename an existing checkpoint file."""
    data = request.json or {}
    old_name = data.get("old_filename", "")
    new_name = data.get("new_filename", "")
    
    if not old_name or not new_name:
        return api_response(400, "error", "Both old and new filenames are required.")
        
    if not new_name.endswith('.pt'):
        new_name += '.pt'
        
    old_path = os.path.join(CHECKPOINT_DIR, old_name)
    new_path = os.path.join(CHECKPOINT_DIR, new_name)
    
    try:
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
            app_logger.info(f"Checkpoint renamed: '{old_name}' -> '{new_name}'")
            return api_response(200, "success", f"Renamed to '{new_name}'.")
        return api_response(404, "error", "Source file not found.")
    except Exception as e:
        log_error(f"Failed renaming checkpoint: '{old_name}'", e)
        return api_response(500, "error", "Failed renaming file.", error=str(e))

# Setup session auto-recovery on server boots
def recover_last_session():
    """Check for completed_model.pt checkpoint and auto-load it."""
    chkp_path = os.path.join(CHECKPOINT_DIR, "completed_model.pt")
    if os.path.exists(chkp_path):
        try:
            checkpoint = torch.load(chkp_path, map_location="cpu")
            h = checkpoint["hyperparams"]
            
            model_state["tokenizer"] = Tokenizer(VOCAB_PATH)
            model_state["tokenizer"].vocab = checkpoint["vocab"]
            model_state["tokenizer"]._build_maps()
            model_state["vocab_size"] = len(checkpoint["vocab"])
            
            device = model_state["device"]
            model = LanguageModel(
                vocab_size=model_state["vocab_size"],
                context_length=h["context_len"],
                dim=h["dim"],
                num_heads=h["num_heads"],
                num_layers=h["num_layers"]
            ).to(device)
            
            model.load_state_dict(checkpoint["model_state_dict"])
            model_state["model"] = model
            
            model_state["context_len"] = h["context_len"]
            model_state["embed_dim"] = h["dim"]
            model_state["num_layers"] = h["num_layers"]
            model_state["num_heads"] = h["num_heads"]
            
            # Restore model metadata
            model_state["active_model_name"] = "completed_model.pt"
            model_state["active_dataset"] = checkpoint.get("dataset_name", "Seed Corpus")
            model_state["active_date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(checkpoint.get("timestamp", os.path.getmtime(chkp_path))))
            
            app_logger.info("Automatically restored last model state from completed_model.pt.")
        except Exception as e:
            log_error("Auto-session restoration failed", e)

recover_last_session()

if __name__ == '__main__':
    # Test executor support
    if len(sys.argv) > 1 and sys.argv[1] == '--test-only':
        print("Test execution hook successful. Exiting.")
        sys.exit(0)
        
    app.run(host='0.0.0.0', port=5000, debug=True)
