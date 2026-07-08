import os
import json
import numpy as np
import torch
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from classifier.dataset import DocumentDataset, get_transforms
from classifier.inference import DocumentClassifier
from extractor.inference import LayoutLMEntityExtractor

def evaluate_classifier():
    print("="*60)
    print("EVALUATING DOCUMENT CLASSIFIER MODEL")
    print("="*60)
    
    # Load dataset
    _, val_transform = get_transforms()
    val_dataset = DocumentDataset(split="val", transform=val_transform)
    
    if len(val_dataset) == 0:
        print("Validation dataset is empty.")
        return
        
    classifier = DocumentClassifier()
    
    y_true = []
    y_pred = []
    
    correct = 0
    total = 0
    
    # Track per-class performance
    class_correct = {c: 0 for c in config.CLASSES}
    class_total = {c: 0 for c in config.CLASSES}
    
    for img_path, label_idx in zip(val_dataset.image_paths, val_dataset.labels):
        true_class = config.CLASSES[label_idx]
        res = classifier.predict(img_path)
        pred_class = res["document_type"]
        
        y_true.append(true_class)
        y_pred.append(pred_class)
        
        class_total[true_class] += 1
        if true_class == pred_class:
            class_correct[true_class] += 1
            correct += 1
        total += 1
        
    accuracy = correct / total if total > 0 else 0
    print(f"\nOverall Classification Accuracy: {accuracy:.4f} ({correct}/{total})\n")
    
    print(f"{'Document Type':<20} | {'Correct':<8} | {'Total':<8} | {'Accuracy':<10}")
    print("-" * 55)
    for c in config.CLASSES:
        corr = class_correct[c]
        tot = class_total[c]
        acc = corr / tot if tot > 0 else 0.0
        print(f"{c:<20} | {corr:<8} | {tot:<8} | {acc:.4%}")
    print("="*60 + "\n")

def evaluate_ner():
    print("="*60)
    print("EVALUATING LAYOUTLM ENTITY EXTRACTION MODEL (NER)")
    print("="*60)
    
    val_json_path = os.path.join(config.NER_DATA_DIR, "ner_val.json")
    if not os.path.exists(val_json_path):
        print(f"Validation NER data not found at {val_json_path}")
        return
        
    with open(val_json_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)
        
    extractor = LayoutLMEntityExtractor()
    if extractor.model is None:
        print("LayoutLM model not loaded.")
        return
        
    # Track TP, FP, FN per label
    metrics = {label: {"tp": 0, "fp": 0, "fn": 0} for label in config.NER_LABELS}
    
    for item in tqdm(val_data, desc="Evaluating samples"):
        text = item["text"]
        true_entities = item["entities"] # List of (start, end, label)
        image_name = item["image_name"]
        class_name = item["class"]
        
        # Build path to image
        img_path = os.path.join(config.CLASSIFIER_DATA_DIR, "val", class_name, image_name)
        if not os.path.exists(img_path):
            continue
            
        # Format true entities as a dictionary of label -> values
        true_dict = {}
        for start, end, label in true_entities:
            val = text[start:end].strip()
            # Apply same cleanup to ground truth values for fair evaluation
            cleaned_val = extractor.post_process_entity(label, val)
            if label not in true_dict:
                true_dict[label] = set()
            true_dict[label].add(cleaned_val)
            
        # Predicted entities using LayoutLM (runs OCR internally on the image path)
        pred_res = extractor.extract_entities(img_path)
        
        # Map predicted back to uppercase label names
        pred_dict = {}
        for k, v in pred_res.items():
            label = k.upper()
            if label in config.NER_LABELS:
                pred_dict[label] = {v}
                
        # Compare and calculate TP/FP/FN
        for label in config.NER_LABELS:
            true_vals = true_dict.get(label, set())
            pred_vals = pred_dict.get(label, set())
            
            for p_val in pred_vals:
                if p_val in true_vals:
                    metrics[label]["tp"] += 1
                else:
                    metrics[label]["fp"] += 1
                    
            for t_val in true_vals:
                if t_val not in pred_vals:
                    metrics[label]["fn"] += 1
                    
    # Print metrics table
    print(f"\n{'Entity Label':<20} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 59)
    
    macro_f1 = []
    for label in config.NER_LABELS:
        tp = metrics[label]["tp"]
        fp = metrics[label]["fp"]
        fn = metrics[label]["fn"]
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0 if fn == 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0 if fp == 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        # Don't average empty labels that weren't present in val data
        if tp + fp + fn > 0:
            macro_f1.append(f1)
            
        print(f"{label:<20} | {precision:.4f}     | {recall:.4f}     | {f1:.4f}")
        
    avg_f1 = np.mean(macro_f1) if macro_f1 else 0.0
    print("-" * 59)
    print(f"LayoutLM Macro-Average F1-Score: {avg_f1:.4f}")
    print("="*60 + "\n")

if __name__ == "__main__":
    evaluate_classifier()
    evaluate_ner()
