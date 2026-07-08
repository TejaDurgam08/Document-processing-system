import os
import re
import json
import torch
from PIL import Image
import pytesseract
from transformers import LayoutLMTokenizer, LayoutLMForTokenClassification
import sys

# Add root directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Configure pytesseract path
if hasattr(config, "TESSERACT_CMD") and os.path.exists(config.TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

class LayoutLMEntityExtractor:
    def __init__(self, model_path=os.path.join(config.MODELS_DIR, "layoutlm_model")):
        self.model_path = model_path
        mapping_path = os.path.join(model_path, "label_mapping.json")
        
        if os.path.exists(model_path) and os.path.exists(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                mappings = json.load(f)
            self.label_map = mappings["label_map"]
            self.id_map = mappings["id_map"]
            
            self.tokenizer = LayoutLMTokenizer.from_pretrained(model_path)
            self.model = LayoutLMForTokenClassification.from_pretrained(model_path)
            self.model.eval()
            
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model.to(self.device)
            print(f"Loaded LayoutLM model from {model_path} onto {self.device}")
        else:
            self.model = None
            print(f"Warning: LayoutLM model not found at {model_path}. Please train the model.")

    # def post_process_entity(self, label, text):
    #     cleaned = text.strip()
        
    #     # Post-process entity values based on type (same logic as spaCy extractor)
    #     if label == "PAN_NUMBER":
    #         cleaned = re.sub(r"\s+", "", cleaned).upper()
    #         match = re.search(r"[A-Z]{5}[0-9]{4}[A-Z]", cleaned)
    #         if match:
    #             cleaned = match.group(0)
                
    #     elif label == "AADHAAR_NUMBER":
    #         digits = re.sub(r"\D", "", cleaned)
    #         if len(digits) == 12:
    #             cleaned = f"{digits[:4]} {digits[4:8]} {digits[8:]}"
                
    #     elif label == "PASSPORT_NUMBER":
    #         cleaned = re.sub(r"\s+", "", cleaned).upper()
    #         match = re.search(r"[A-Z][0-9]{7}", cleaned)
    #         if match:
    #             cleaned = match.group(0)
                
    #     elif label == "IFSC_CODE":
    #         cleaned = re.sub(r"\s+", "", cleaned).upper()
    #         match = re.search(r"[A-Z]{4}0[A-Z0-9]{6}", cleaned)
    #         if match:
    #             cleaned = match.group(0)
                
    #     elif label == "AMOUNT":
    #         cleaned = cleaned.replace("INR", "").replace("Rs.", "").replace("$", "").strip()
            
    #     elif label == "DATE" or label == "DOB":
    #         cleaned = re.sub(r"\s*/\s*", "/", cleaned)
    #         cleaned = re.sub(r"\s*-\s*", "-", cleaned)
            
    #     return cleaned


    def post_process_entity(self, label, text):
        cleaned = text.strip()

        if not cleaned:
            return cleaned

        # -------------------------------
        # PERSONAL INFORMATION
        # -------------------------------

        if label == "NAME":
            # Remove extra spaces and convert to title case
            cleaned = re.sub(r"\s+", " ", cleaned)
            cleaned = cleaned.title()

        elif label == "GENDER":
            cleaned = cleaned.strip().lower()

            gender_map = {
                "m": "Male",
                "male": "Male",
                "f": "Female",
                "female": "Female",
                "other": "Other",
                "transgender": "Other"
            }

            cleaned = gender_map.get(cleaned, cleaned.title())

        elif label == "ADDRESS":
            # Collapse multiple spaces
            cleaned = re.sub(r"\s+", " ", cleaned)

            # Remove repeated commas
            cleaned = re.sub(r",+", ",", cleaned)

            cleaned = cleaned.strip(" ,")

        elif label in ["DATE", "DOB"]:
            cleaned = cleaned.strip()

            # Normalize separators
            cleaned = re.sub(r"\s*/\s*", "/", cleaned)
            cleaned = re.sub(r"\s*-\s*", "-", cleaned)
            cleaned = re.sub(r"\s*\.\s*", ".", cleaned)

        # -------------------------------
        # IDENTITY DOCUMENTS
        # -------------------------------

        elif label == "PAN_NUMBER":
            cleaned = re.sub(r"\s+", "", cleaned).upper()

            match = re.search(r"[A-Z]{5}[0-9]{4}[A-Z]", cleaned)

            if match:
                cleaned = match.group(0)

        elif label == "AADHAAR_NUMBER":
            digits = re.sub(r"\D", "", cleaned)

            if len(digits) == 12:
                cleaned = f"{digits[:4]} {digits[4:8]} {digits[8:]}"

        elif label == "PASSPORT_NUMBER":
            cleaned = re.sub(r"\s+", "", cleaned).upper()

            match = re.search(r"[A-Z][0-9]{7}", cleaned)

            if match:
                cleaned = match.group(0)

        # -------------------------------
        # FINANCIAL
        # -------------------------------

        elif label == "ACCOUNT_NUMBER":
            # Keep digits only
            digits = re.sub(r"\D", "", cleaned)

            if 8 <= len(digits) <= 18:
                cleaned = digits

        elif label == "IFSC_CODE":
            cleaned = re.sub(r"\s+", "", cleaned).upper()

            match = re.search(r"[A-Z]{4}0[A-Z0-9]{6}", cleaned)

            if match:
                cleaned = match.group(0)

        elif label == "INVOICE_NUMBER":
            cleaned = cleaned.upper()

            # Remove spaces
            cleaned = re.sub(r"\s+", "", cleaned)

            # Keep common invoice characters
            cleaned = re.sub(r"[^A-Z0-9\-_/]", "", cleaned)

        elif label == "AMOUNT":
            cleaned = cleaned.upper()

            # Remove common currency symbols
            cleaned = re.sub(
                r"(INR|RS\.?|₹|\$|USD|EUR|GBP)",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

            cleaned = cleaned.strip()

            # Keep only digits, commas and decimal
            match = re.search(r"[\d,]+(?:\.\d{1,2})?", cleaned)

            if match:
                cleaned = match.group(0)

        return cleaned

    def extract_entities(self, image_path_or_pil):
        if self.model is None:
            print("LayoutLM model not initialized.")
            return {}
            
        # Load image
        if isinstance(image_path_or_pil, str):
            if not os.path.exists(image_path_or_pil):
                print(f"Image not found at {image_path_or_pil}")
                return {}
            img = Image.open(image_path_or_pil)
        else:
            img = image_path_or_pil
            
        w, h = img.size
        
        # Run pytesseract to get word coordinates
        try:
            ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        except Exception as e:
            print(f"Error running OCR: {e}")
            return {}
            
        words = []
        boxes = []
        n_words = len(ocr_data['text'])
        
        for i in range(n_words):
            word_text = ocr_data['text'][i].strip()
            if not word_text:
                continue
                
            left = ocr_data['left'][i]
            top = ocr_data['top'][i]
            width = ocr_data['width'][i]
            height = ocr_data['height'][i]
            
            x0 = max(0, min(1000, int(1000 * left / w)))
            y0 = max(0, min(1000, int(1000 * top / h)))
            x1 = max(0, min(1000, int(1000 * (left + width) / w)))
            y1 = max(0, min(1000, int(1000 * (top + height) / h)))
            
            words.append(word_text)
            boxes.append([x0, y0, x1, y1])
            
        if not words:
            return {}
            
        # Prepare inputs for LayoutLM
        input_ids = []
        bbox = []
        subword_to_word_idx = []
        
        input_ids.append(self.tokenizer.cls_token_id)
        bbox.append([0, 0, 0, 0])
        subword_to_word_idx.append(-1)
        
        for word_idx, (word, box) in enumerate(zip(words, boxes)):
            word_tokens = self.tokenizer.tokenize(word)
            if not word_tokens:
                continue
            for i, token in enumerate(word_tokens):
                input_ids.append(self.tokenizer.convert_tokens_to_ids(token))
                bbox.append(box)
                subword_to_word_idx.append(word_idx)
                
        input_ids.append(self.tokenizer.sep_token_id)
        bbox.append([1000, 1000, 1000, 1000])
        subword_to_word_idx.append(-1)
        
        # Max sequence length truncation
        max_seq_length = 512
        if len(input_ids) > max_seq_length:
            input_ids = input_ids[:max_seq_length]
            bbox = bbox[:max_seq_length]
            subword_to_word_idx = subword_to_word_idx[:max_seq_length]
            
        # Tensors
        input_ids_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        bbox_tensor = torch.tensor([bbox], dtype=torch.long).to(self.device)
        attention_mask_tensor = torch.tensor([[1] * len(input_ids)], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids_tensor,
                bbox=bbox_tensor,
                attention_mask=attention_mask_tensor
            )
            predictions = torch.argmax(outputs.logits, dim=-1)[0].cpu().numpy()
            
        # Align subword predictions to original words (taking the first subword label)
        word_labels = ["O"] * len(words)
        word_seen = set()
        for token_idx, word_idx in enumerate(subword_to_word_idx):
            if word_idx == -1:
                continue
            if word_idx not in word_seen:
                pred_id = predictions[token_idx]
                pred_label = self.id_map.get(str(pred_id), "O")
                word_labels[word_idx] = pred_label
                word_seen.add(word_idx)
                
        # Parse labels to reconstruct BIO entities
        extracted = {}
        active_entity_label = None
        active_entity_words = []
        
        def save_active_entity():
            nonlocal active_entity_label, active_entity_words
            if active_entity_label and active_entity_words:
                val = " ".join(active_entity_words)
                cleaned_val = self.post_process_entity(active_entity_label, val)
                key = active_entity_label.lower()
                # Store the entity (take the first found)
                if key not in extracted:
                    extracted[key] = cleaned_val
                active_entity_words = []
                active_entity_label = None
                
        for word, label in zip(words, word_labels):
            if label.startswith("B-"):
                save_active_entity()
                active_entity_label = label[2:]
                active_entity_words = [word]
            elif label.startswith("I-") and active_entity_label and label[2:] == active_entity_label:
                active_entity_words.append(word)
            else:
                save_active_entity()
        save_active_entity()
        
        return extracted

if __name__ == "__main__":
    extractor = LayoutLMEntityExtractor()
    print("LayoutLM Entity Extractor initialized.")
