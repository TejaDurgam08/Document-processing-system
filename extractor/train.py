import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import LayoutLMTokenizer, LayoutLMForTokenClassification
from torch.optim import AdamW
from tqdm import tqdm
import sys

# Add root directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class LayoutDataset(Dataset):
    def __init__(self, json_path, tokenizer, label_map, max_seq_length=256):
        with open(json_path, "r", encoding="utf-8") as f:
            self.data = json.load(f)
            
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_seq_length = max_seq_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        words = item['words']
        boxes = item['boxes']
        labels = item['labels']

        input_ids = []
        token_boxes = []
        token_labels = []
        
        # Start token [CLS]
        input_ids.append(self.tokenizer.cls_token_id)
        token_boxes.append([0, 0, 0, 0])
        token_labels.append(-100) # Ignored in PyTorch CrossEntropyLoss
        
        for word, box, label in zip(words, boxes, labels):
            # Tokenize word
            word_tokens = self.tokenizer.tokenize(word)
            if not word_tokens:
                continue
                
            label_id = self.label_map.get(label, self.label_map["O"])
            
            # Map subwords: first subword gets the entity label, rest get -100 (ignored)
            for i, token in enumerate(word_tokens):
                input_ids.append(self.tokenizer.convert_tokens_to_ids(token))
                token_boxes.append(box)
                if i == 0:
                    token_labels.append(label_id)
                else:
                    token_labels.append(-100)
                    
        # Truncate to max_seq_length - 1 (leave space for [SEP])
        if len(input_ids) > self.max_seq_length - 1:
            input_ids = input_ids[:self.max_seq_length - 1]
            token_boxes = token_boxes[:self.max_seq_length - 1]
            token_labels = token_labels[:self.max_seq_length - 1]
            
        # End token [SEP]
        input_ids.append(self.tokenizer.sep_token_id)
        token_boxes.append([1000, 1000, 1000, 1000])
        token_labels.append(-100)
        
        # Create attention mask
        attention_mask = [1] * len(input_ids)
        
        # Padding
        padding_length = self.max_seq_length - len(input_ids)
        input_ids += [self.tokenizer.pad_token_id] * padding_length
        token_boxes += [[0, 0, 0, 0]] * padding_length
        token_labels += [-100] * padding_length
        attention_mask += [0] * padding_length
        
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "bbox": torch.tensor(token_boxes, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(token_labels, dtype=torch.long)
        }

def train_layoutlm():
    # 1. Setup Label Map based on configured entity types
    labels_list = ["O"]
    for label in config.NER_LABELS:
        labels_list.append(f"B-{label}")
        labels_list.append(f"I-{label}")
        
    label_map = {label: i for i, label in enumerate(labels_list)}
    
    # Save label mappings in models directory
    model_save_dir = os.path.join(config.MODELS_DIR, "layoutlm_model")
    os.makedirs(model_save_dir, exist_ok=True)
    
    mapping_path = os.path.join(model_save_dir, "label_mapping.json")
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump({
            "label_map": label_map,
            "id_map": {str(v): k for k, v in label_map.items()}
        }, f, indent=2)
    print(f"Saved label mappings to {mapping_path}")

    # 2. Initialize Tokenizer & Model
    print("Loading LayoutLM tokenizer and base model...")
    tokenizer = LayoutLMTokenizer.from_pretrained("microsoft/layoutlm-base-uncased")
    model = LayoutLMForTokenClassification.from_pretrained(
        "microsoft/layoutlm-base-uncased", 
        num_labels=len(label_map)
    )

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model loaded and placed on device: {device}")

    # 3. Create Datasets and DataLoaders
    train_json = os.path.join(config.NER_DATA_DIR, "layoutlm_train.json")
    val_json = os.path.join(config.NER_DATA_DIR, "layoutlm_val.json")
    
    if not os.path.exists(train_json) or not os.path.exists(val_json):
        print("Error: Prepared LayoutLM json files not found. Please run prepare_data.py first.")
        return

    train_dataset = LayoutDataset(train_json, tokenizer, label_map)
    val_dataset = LayoutDataset(val_json, tokenizer, label_map)
    
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    # 4. Training loop
    optimizer = AdamW(model.parameters(), lr=5e-5)
    epochs = 5
    
    print("Starting LayoutLM training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_predictions = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            input_ids = batch["input_ids"].to(device)
            bbox = batch["bbox"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(
                input_ids=input_ids,
                bbox=bbox,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Simple token accuracy metrics
            predictions = torch.argmax(logits, dim=-1)
            active_loss = labels != -100
            
            correct_predictions += torch.sum((predictions == labels) & active_loss).item()
            total_predictions += torch.sum(active_loss).item()
            
            # Clear CUDA cache periodically
            if device.type == "cuda":
                torch.cuda.empty_cache()
            
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = correct_predictions / total_predictions if total_predictions > 0 else 0
        print(f"Epoch {epoch+1} Loss: {epoch_loss:.4f} | Token Accuracy: {epoch_acc:.4%} ")
        
        # Simple Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                bbox = batch["bbox"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                
                outputs = model(
                    input_ids=input_ids,
                    bbox=bbox,
                    attention_mask=attention_mask,
                    labels=labels
                )
                
                val_loss += outputs.loss.item()
                predictions = torch.argmax(outputs.logits, dim=-1)
                active_loss = labels != -100
                val_correct += torch.sum((predictions == labels) & active_loss).item()
                val_total += torch.sum(active_loss).item()
                
                # Clear CUDA cache periodically
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                
        val_epoch_loss = val_loss / len(val_loader)
        val_epoch_acc = val_correct / val_total if val_total > 0 else 0
        print(f"Validation Loss: {val_epoch_loss:.4f} | Validation Token Accuracy: {val_epoch_acc:.4%}\n")

    # 5. Save model and tokenizer
    print(f"Saving model and tokenizer to {model_save_dir}...")
    model.save_pretrained(model_save_dir)
    tokenizer.save_pretrained(model_save_dir)
    print("Saving completed successfully!")

if __name__ == "__main__":
    train_layoutlm()
