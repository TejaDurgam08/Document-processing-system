import torch
import torch.nn as nn
import torchvision.models as models

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# def get_model(num_classes=len(config.CLASSES), pretrained=True):
#     # Try using the newer weights API, fallback to pretrained flag if older version
#     try:
#         from torchvision.models import MobileNet_V3_Small_Weights
#         weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
#         model = models.mobilenet_v3_small(weights=weights)
#     except Exception:
#         # Fallback for older torchvision versions
#         model = models.mobilenet_v3_small(pretrained=pretrained)
        
#     # Modify the classifier head
#     # MobileNetV3 small classifier has structure: Linear(576, 1024), Hardswish, Dropout, Linear(1024, 1000)
#     in_features = model.classifier[3].in_features
#     model.classifier[3] = nn.Linear(in_features, num_classes)
    
#     return model



def get_model(num_classes=len(config.CLASSES), pretrained=True, freeze_backbone=True):
    try:
        from torchvision.models import EfficientNet_B0_Weights
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
    except Exception:
        model = models.efficientnet_b0(pretrained=pretrained)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)

    return model

if __name__ == "__main__":
    model = get_model(7)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print("Model loaded successfully. Output shape:", output.shape)
