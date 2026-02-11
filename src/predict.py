import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import sys
import argparse

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from src.model import get_model

def predict_image(image_path, model_path=None):
    # Load Model
    model = get_model()
    
    if model_path is None:
        model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
    
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
            print(f"Loaded model from {model_path}")
        except Exception as e:
             print(f"Error loading model: {e}")
             print("Using random weights (prediction will be meaningless)")
    else:
        print("No saved model found. Using random weights (prediction will be meaningless).")

    model.eval()

    # Preprocess Image
    transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        image = Image.open(image_path).convert('RGB')
        image = transform(image).unsqueeze(0) # Add batch dimension
        image = image.to(config.DEVICE)
    except Exception as e:
        print(f"Error processing image {image_path}: {e}")
        return

    # Predict
    with torch.no_grad():
        outputs = model(image)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)
        
        # Mapping (This assumes class 0 is Fake and 1 is Real, or vice versa. 
        # Ideally, we should save class_to_idx mapping during training)
        # Based on alphabetic order of folders 'fake' and 'real':
        # 0: fake, 1: real
        class_names = ['Fake', 'Real'] 
        predicted_class = class_names[preds.item()]
        confidence = probs[0][preds.item()].item()

    print(f"Image: {image_path}")
    print(f"Prediction: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict class for an image")
    parser.add_argument("--image_path", type=str, required=True, help="Path to the image")
    parser.add_argument("--model_path", type=str, help="Path to the trained model (optional)")
    
    args = parser.parse_args()
    predict_image(args.image_path, args.model_path)
