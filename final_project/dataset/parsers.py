# ==============================================================================
# File: parsers.py
# Purpose: Handle text extraction from PDF, DOCX, TXT, Markdown, and CSV files.
# Why this file exists: To isolate extraction logic from web server operations
#                      and log parser actions cleanly to upload logs.
# How it communicates with other files:
#   - Imported by backend/app.py to read files uploaded by users.
# ==============================================================================

import os
import csv
import re
from pypdf import PdfReader
import docx
import sys

# Setup relative sys.path to resolve parent import (backend.logger)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backend.logger import upload_logger, log_error

def parse_txt(file_path: str) -> str:
    """Read plain text files using standard utf-8 decoding."""
    upload_logger.info(f"Running TXT parser on: {os.path.basename(file_path)}")
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def parse_markdown(file_path: str) -> str:
    """Read Markdown documents and remove structural symbol clutter."""
    upload_logger.info(f"Running Markdown parser on: {os.path.basename(file_path)}")
    text = parse_txt(file_path)
    # Strip markdown headers, links, and bold formatting indicators
    text = re.sub(r'#+\s+', '', text)
    text = re.sub(r'\*\*|__', '', text)
    text = re.sub(r'\*|_', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    return text

def parse_docx(file_path: str) -> str:
    """Extract and aggregate paragraphs from DOCX structures."""
    upload_logger.info(f"Running DOCX parser on: {os.path.basename(file_path)}")
    doc = docx.Document(file_path)
    return "\n".join([p.text for p in doc.paragraphs])

def parse_pdf(file_path: str) -> str:
    """Extract character sequences across PDF document pages."""
    upload_logger.info(f"Running PDF parser on: {os.path.basename(file_path)}")
    reader = PdfReader(file_path)
    text = ""
    for idx, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        upload_logger.debug(f"PDF Page {idx + 1} extracted {len(page_text)} chars.")
        text += page_text
    return text

def parse_csv(file_path: str) -> str:
    """Extract records from CSV and concatenate elements with spaces."""
    upload_logger.info(f"Running CSV parser on: {os.path.basename(file_path)}")
    rows = []
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        for row in reader:
            if row:
                rows.append(" ".join(row))
    return "\n".join(rows)

def parse_document(file_path: str) -> str:
    """Delegate document path to correct parser according to its extension."""
    if not os.path.exists(file_path):
        msg = f"Target file path not found: {file_path}"
        log_error(msg)
        raise FileNotFoundError(msg)
        
    _, ext = os.path.splitext(file_path.lower())
    try:
        if ext == ".txt":
            return parse_txt(file_path)
        elif ext in [".md", ".markdown"]:
            return parse_markdown(file_path)
        elif ext == ".docx":
            return parse_docx(file_path)
        elif ext == ".pdf":
            return parse_pdf(file_path)
        elif ext == ".csv":
            return parse_csv(file_path)
        else:
            msg = f"Unsupported file extension: {ext}"
            log_error(msg)
            raise ValueError(msg)
    except Exception as e:
        log_error(f"Error parsing file '{file_path}'", e)
        raise e

if __name__ == "__main__":
    print("Parsers submodule initialized.")
