import torch
import torch.nn as nn
import torchvision.models as models
import os
import sys

# Test config simulation
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

try:
    print("Importing resnet18...")
    model = models.resnet18(pretrained=True)
    print("ResNet18 loaded successfully.")
    
    print("Modifying FC layer...")
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    print("FC layer modified.")
    
    print(f"Moving to {DEVICE}...")
    model = model.to(DEVICE)
    print("Moved to device successfully.")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
