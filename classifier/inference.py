import os
import torch
from PIL import Image
import torchvision.transforms as transforms
import torch.nn.functional as F

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from classifier.model import get_model

class DocumentClassifier:
    def __init__(self, model_path=config.CLASSIFIER_MODEL_PATH):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = get_model(num_classes=len(config.CLASSES), pretrained=False)
        
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device,  weights_only=True))
            print(f"Loaded classifier model from {model_path}")
        else:
            print(f"Warning: Classifier model checkpoint not found at {model_path}. Please train the model.")
            
        self.model.to(self.device)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image_path_or_pil):
        if isinstance(image_path_or_pil, str):
            if not os.path.exists(image_path_or_pil):
                raise FileNotFoundError(f"Image file not found: {image_path_or_pil}")
            img = Image.open(image_path_or_pil).convert("RGB")
        else:
            img = image_path_or_pil.convert("RGB")
            
        
        # Preprocess
        tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            confidence, class_idx = torch.max(probabilities, 0)
            
        predicted_class = config.CLASSES[class_idx.item()]
        
        return {
            "document_type": predicted_class,
            "confidence": round(confidence.item(), 4)
        }

if __name__ == "__main__":
    # Test wrapper
    classifier = DocumentClassifier()
    print("Classifier initialized successfully.")
