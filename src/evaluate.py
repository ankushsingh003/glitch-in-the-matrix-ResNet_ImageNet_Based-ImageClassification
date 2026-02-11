import torch
import torch.nn as nn
from tqdm import tqdm
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.dataset import get_dataloaders
from src.model import get_model

def evaluate_model():
    # Data loaders
    _, _, test_loader, _ = get_dataloaders()
    if not test_loader:
        print("Test data not found. Exiting.")
        return

    # Load Model
    model = get_model()
    model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path))
        print(f"Loaded model from {model_path}")
    else:
        print("No saved model found. Evaluating random model.")

    criterion = nn.CrossEntropyLoss()
    model.eval()

    test_loss = 0.0
    test_corrects = 0

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Testing"):
            inputs = inputs.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)

            test_loss += loss.item() * inputs.size(0)
            test_corrects += torch.sum(preds == labels.data)
    
    test_loss = test_loss / len(test_loader.dataset)
    test_acc = test_corrects.double() / len(test_loader.dataset)

    print(f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")

if __name__ == "__main__":
    evaluate_model()
