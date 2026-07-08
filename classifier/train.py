import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from classifier.dataset import DocumentDataset, get_transforms
from classifier.model import get_model

def calculate_metrics(preds, targets, num_classes):
    # Calculate accuracy
    correct = (preds == targets).sum().item()
    total = len(targets)
    accuracy = correct / total if total > 0 else 0
    
    # Calculate precision, recall per class and macro-average
    # Hand-written to avoid external dependency issues and keep it clean
    precision_list = []
    recall_list = []
    
    for c in range(num_classes):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        precision_list.append(precision)
        recall_list.append(recall)
        
    macro_precision = np.mean(precision_list)
    macro_recall = np.mean(recall_list)
    f1_list = [2 * (p * r) / (p + r) if (p + r) > 0 else 0 for p, r in zip(precision_list, recall_list)]
    macro_f1 = np.mean(f1_list)
    
    return accuracy, macro_precision, macro_recall, macro_f1

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Get transforms and datasets
    train_transform, val_transform = get_transforms()
    train_dataset = DocumentDataset(split="train", transform=train_transform)
    val_dataset = DocumentDataset(split="val", transform=val_transform)
    
    # Check if data exists
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        print("Error: Train or validation dataset is empty. Run generator.py first.")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0,)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Load model
    model = get_model(num_classes=len(config.CLASSES), pretrained=True)
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    best_val_loss = float("inf")
    
    # Metrics logging
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [],
        "val_f1": []
    }
    
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        all_preds = []
        all_targets = []
        
        print(f"\nEpoch {epoch+1}/{config.NUM_EPOCHS}")
        for images, labels in tqdm(train_loader, desc="Training"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc, _, _, _ = calculate_metrics(np.array(all_preds), np.array(all_targets), len(config.CLASSES))
        
        # Validation phase
        model.eval()
        running_val_loss = 0.0
        all_val_preds = []
        all_val_targets = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                all_val_preds.extend(preds.cpu().numpy())
                all_val_targets.extend(labels.cpu().numpy())
                
        epoch_val_loss = running_val_loss / len(val_dataset)
        epoch_val_acc, val_prec, val_rec, val_f1 = calculate_metrics(
            np.array(all_val_preds), np.array(all_val_targets), len(config.CLASSES)
        )
        
        print(f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # Log history
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        history["val_f1"].append(val_f1)
        
        # Save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), config.CLASSIFIER_MODEL_PATH)
            print(f"Saved new best model to {config.CLASSIFIER_MODEL_PATH}")
            
    # Plot results
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["val_loss"], label="Val Loss")
    plt.title("Loss vs Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history["train_acc"], label="Train Accuracy")
    plt.plot(history["val_acc"], label="Val Accuracy")
    plt.title("Accuracy vs Epochs")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()
    
    plot_path = os.path.join(config.MODELS_DIR, "classifier_training_metrics.png")
    plt.savefig(plot_path)
    print(f"Saved training metric plots to {plot_path}")

if __name__ == "__main__":
    train_model()
