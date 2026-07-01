# ==============================================================================
# File: logger.py
# Purpose: Define a multi-channel logging utility for the SLM application.
# Why this file exists: To write separated, structured logs for application
#                      requests, uploads, training progress, generation steps,
#                      and errors, ensuring proper debugging capabilities.
# How it communicates with other files: Used by app.py, trainer.py, and parsers.py.
# ==============================================================================

import os
import logging

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIR = os.path.join(BASE_DIR, 'logs')
os.makedirs(LOG_DIR, exist_ok=True)

def setup_logger(name: str, log_file: str, level=logging.INFO) -> logging.Logger:
    """
    Purpose: Initialize a logger writing to a specific log file path.
    Inputs: name (str), log_file (str), level (logging constant)
    Outputs: logging.Logger instance
    """
    formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    file_path = os.path.join(LOG_DIR, log_file)
    handler = logging.FileHandler(file_path, encoding='utf-8')
    handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Clear existing handlers to prevent duplicate logging
    if logger.hasHandlers():
        logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False
    
    return logger

# Initialize key system loggers
app_logger = setup_logger('app', 'app.log')
upload_logger = setup_logger('upload', 'upload.log')
training_logger = setup_logger('training', 'training.log')
inference_logger = setup_logger('inference', 'inference.log')
error_logger = setup_logger('error', 'errors.log', level=logging.ERROR)

def log_error(msg: str, exc: Exception = None):
    """Log an exception traceback and message."""
    if exc:
        error_logger.exception(f"{msg} - Exception: {str(exc)}")
    else:
        error_logger.error(msg)
