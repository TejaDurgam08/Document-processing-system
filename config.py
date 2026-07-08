import os

# Root project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Subdirectories for data
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
CLASSIFIER_DATA_DIR = os.path.join(DATA_DIR, "classifier")
NER_DATA_DIR = os.path.join(DATA_DIR, "ner")

# Subdirectories for models
CLASSIFIER_MODEL_PATH = os.path.join(MODELS_DIR, "classifier.pth")
NER_MODEL_DIR = os.path.join(MODELS_DIR, "ner_model")

# Document classes
CLASSES = [
    "AADHAAR_CARD",
    "PAN_CARD",
    "DRIVING_LICENSE",
    "PASSPORT",
    "BANK_STATEMENT",
    "INVOICE",
    "UTILITY_BILL"
]

# Classification configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 0.0001


TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# NER configuration
NER_LABELS = [
    "NAME", "DOB", "GENDER", "ADDRESS",
    "PAN_NUMBER", "AADHAAR_NUMBER", "PASSPORT_NUMBER",
    "INVOICE_NUMBER", "ACCOUNT_NUMBER", "IFSC_CODE", "AMOUNT", "DATE"
]

# Create directories if they do not exist
for path in [DATA_DIR, MODELS_DIR, RAW_DATA_DIR, CLASSIFIER_DATA_DIR, NER_DATA_DIR]:
    os.makedirs(path, exist_ok=True)
