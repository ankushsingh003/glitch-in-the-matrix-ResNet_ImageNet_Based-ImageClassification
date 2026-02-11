import torch
import torch.nn as nn
from torchvision import models
try:
    import config
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config

def get_model(num_classes=config.NUM_CLASSES, pretrained=True):
    model = models.resnet18(pretrained=pretrained)
    
    # Freeze layers (optional, usually good for small datasets)
    # for param in model.parameters():
    #     param.requires_grad = False
    
    # Replace the final fully connected layer
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    
    return model.to(config.DEVICE)

if __name__ == "__main__":
    model = get_model()
    print(model)
