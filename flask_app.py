from flask import Flask, request, jsonify, render_template
import os
import sys
import torch
from torchvision import transforms
from PIL import Image

# Add src to path
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

import config
from src.model import get_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load Model
def load_model():
    try:
        model = get_model(pretrained=False) # Start with random weights to be safe
        model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
            print("Loaded best model.")
        else:
            print("Using random weights.")
        model.eval()
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

model = load_model()

# Preprocessing
def process_image(image_path):
    transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0).to(config.DEVICE)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    
    if file:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        if model:
            try:
                img_tensor = process_image(filepath)
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)
                
                class_names = ['Fake', 'Real']
                result = class_names[preds.item()]
                confidence = probs[0][preds.item()].item()
                
                return jsonify({
                    'result': result,
                    'confidence': f"{confidence:.2%}",
                    'real_prob': f"{probs[0][1].item():.2%}",
                    'fake_prob': f"{probs[0][0].item():.2%}",
                    'image_url': filepath
                })
            except Exception as e:
                return jsonify({'error': str(e)})
        else:
            return jsonify({'error': 'Model not loaded'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
