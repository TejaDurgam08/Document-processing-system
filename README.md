# Intelligent Document Processing (IDP) System with LayoutLM

An end-to-end intelligent document processing pipeline designed to classify Indian documents, run OCR, and retrieve structured identity/financial entities using a custom-trained **LayoutLM** layout-aware multimodal transformer.



---


## Installation & Setup

### 1. Prerequisites
- **Python 3.10+** (System is tested on Python 3.12.7)
- **Tesseract OCR (Windows)**:
  1. Download and run the installer from [Tesseract OCR for Windows (UB Mannheim)](https://github.com/UB-Mannheim/tesseract/wiki).
  2. The default installation path is `C:\Program Files\Tesseract-OCR\tesseract.exe`. If you use a custom path, update the `TESSERACT_CMD` variable in config.py
- **Poppler (Windows - for PDF support)**:
  1. Download Poppler for Windows from [poppler-windows releases](https://github.com/oschwartz10612/poppler-windows/releases).
  2. Extract the archive and add the `bin/` folder to your system environment variables `PATH`.

### 2. Setup Virtual Environment
Run the following commands in the project directory:
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Command Prompt:
.\venv\Scripts\activate.bat
# On PowerShell:
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
# Install core requirements
.\venv\Scripts\pip install -r requirements.txt
.\venv\Scripts\pip install click
```

---

## Pipeline Operations

### Step 1: Train the models

```bash
python initialize_models.py

```
In this step:

Generates 350 high-fidelity mock Indian document images and structured texts, writing them directly to `data/`

Trains the  classifier model. Saves accuracy metrics and plots:

Runs OCR on the synthetic images, aligns word bounding boxes, and generates LayoutLM token-level BIO datasets

Trains the layout-aware transformer model for token classification on GPU/CUDA


### Step 2: Run End-to-End Inference
Process any image or PDF to classify the document and extract its structured details:
```bash
# Run CLI inference
python run_pipeline.py "path/to/your/document.png"

# Save structured output to JSON file
python run_pipeline.py "path/to/your/document.png" --output "results.json"
```

### Step 3: Evaluate Model Performance
Runs validation benchmarks on both the classifier and LayoutLM NER models, printing a full metrics report:
```bash
python evaluate_pipeline.py
```