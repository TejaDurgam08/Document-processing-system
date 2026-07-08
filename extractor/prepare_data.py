import os
import json
import difflib
from PIL import Image
import pytesseract
from tqdm import tqdm
import sys

# Add root directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Configure pytesseract path
if hasattr(config, "TESSERACT_CMD") and os.path.exists(config.TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD

def prepare_split_data(split_name):
    json_path = os.path.join(config.NER_DATA_DIR, f"ner_{split_name}.json")
    output_path = os.path.join(config.NER_DATA_DIR, f"layoutlm_{split_name}.json")
    
    if not os.path.exists(json_path):
        print(f"Error: {json_path} does not exist. Please generate data first.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Preparing LayoutLM dataset for {split_name} split ({len(data)} samples)...")
    prepared_dataset = []

    for item in tqdm(data):
        text = item["text"]
        entities = item["entities"] # List of [start, end, label]
        image_name = item["image_name"]
        class_name = item["class"]
        
        # Locate corresponding image file
        img_path = os.path.join(config.CLASSIFIER_DATA_DIR, split_name, class_name, image_name)
        if not os.path.exists(img_path):
            print(f"Warning: Image not found at {img_path}, skipping.")
            continue
            
        try:
            img = Image.open(img_path)
            w, h = img.size
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            continue
            
        # Run pytesseract OCR to get word bounding boxes
        try:
            ocr_data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        except Exception as e:
            print(f"Error running OCR on {image_name}: {e}")
            continue
            
        ocr_words = []
        n_words = len(ocr_data['text'])
        
        for i in range(n_words):
            word_text = ocr_data['text'][i].strip()
            # Filter out empty strings
            if not word_text:
                continue
                
            left = ocr_data['left'][i]
            top = ocr_data['top'][i]
            width = ocr_data['width'][i]
            height = ocr_data['height'][i]
            
            # Normalize boxes to [0, 1000] range
            x0 = max(0, min(1000, int(1000 * left / w)))
            y0 = max(0, min(1000, int(1000 * top / h)))
            x1 = max(0, min(1000, int(1000 * (left + width) / w)))
            y1 = max(0, min(1000, int(1000 * (top + height) / h)))
            
            ocr_words.append({
                'text': word_text,
                'box': [x0, y0, x1, y1]
            })
            
        if not ocr_words:
            continue
            
        # Reconstruct OCR text stream and track word character spans
        ocr_text_stream = ""
        word_spans = []
        for word in ocr_words:
            wt = word['text']
            start = len(ocr_text_stream)
            ocr_text_stream += wt + " "
            end = start + len(wt)
            word_spans.append((start, end))
            
        # Align OCR text with ground-truth text to identify where OCR words fit in GT
        matcher = difflib.SequenceMatcher(None, text, ocr_text_stream)
        matching_blocks = matcher.get_matching_blocks()
        
        word_gt_indices = []
        for ocr_start, ocr_end in word_spans:
            gt_starts = []
            gt_ends = []
            for gt_idx, ocr_idx, length in matching_blocks:
                overlap_start = max(ocr_start, ocr_idx)
                overlap_end = min(ocr_end, ocr_idx + length)
                if overlap_start < overlap_end:
                    gt_starts.append(gt_idx + (overlap_start - ocr_idx))
                    gt_ends.append(gt_idx + (overlap_end - ocr_idx))
            if gt_starts:
                word_gt_indices.append((min(gt_starts), max(gt_ends)))
            else:
                word_gt_indices.append(None)
                
        # Assign BIO labels based on overlap with ground-truth entities
        gt_entities = sorted(entities, key=lambda x: x[0])
        labels = []
        
        for idx, (word, gt_span) in enumerate(zip(ocr_words, word_gt_indices)):
            if gt_span is None:
                labels.append("O")
                continue
                
            w_start, w_end = gt_span
            assigned_label = "O"
            
            for ent_start, ent_end, ent_label in gt_entities:
                # Check overlap between word ground-truth span and entity span
                if max(w_start, ent_start) < min(w_end, ent_end):
                    # Check if any prior word mapped to this same entity span
                    is_first = True
                    for prev_idx in range(idx):
                        prev_span = word_gt_indices[prev_idx]
                        if prev_span is not None:
                            p_start, p_end = prev_span
                            if max(p_start, ent_start) < min(p_end, ent_end):
                                is_first = False
                                break
                    if is_first:
                        assigned_label = f"B-{ent_label}"
                    else:
                        assigned_label = f"I-{ent_label}"
                    break
            labels.append(assigned_label)
            
        prepared_sample = {
            'image_name': image_name,
            'class': class_name,
            'words': [w['text'] for w in ocr_words],
            'boxes': [w['box'] for w in ocr_words],
            'labels': labels
        }
        prepared_dataset.append(prepared_sample)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(prepared_dataset, f, indent=2, ensure_ascii=False)
    print(f"Successfully processed and saved {len(prepared_dataset)} LayoutLM samples to {output_path}")

if __name__ == "__main__":
    prepare_split_data("train")
    prepare_split_data("val")
