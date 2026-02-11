import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import os
import sys

# Add src to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

import config
from src.model import get_model

# Page Config
st.set_page_config(
    page_title="Fake vs Real Classifier",
    page_icon="🕵️",
    layout="centered"
)

# Title and Description
st.title("🕵️ Fake vs Real Image Classifier")
st.write("Upload an image to detect if it's **Fake** or **Real**.")

# Load Model (Cached)
@st.cache_resource
def load_classifier_model():
    model = get_model()
    model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
    
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    else:
        st.warning("No trained model found! Using random weights for demonstration.")
        return model

model = load_classifier_model()

# Image Preprocessing
def process_image(image):
    transform = transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0).to(config.DEVICE)

# File Uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display Image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button('Predict'):
        if model:
            with st.spinner('Analyzing pixel patterns...'):
                # Prepare image
                img_tensor = process_image(image)
                
                # Predict
                model.eval()
                with torch.no_grad():
                    outputs = model(img_tensor)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    _, preds = torch.max(outputs, 1)
                
                # Classes (0: Fake, 1: Real - verifying this mapping is crucial)
                # Assuming alphabetical order from dataset folder names: fake, real
                class_names = ['Fake', 'Real']
                prediction = class_names[preds.item()]
                confidence = probs[0][preds.item()].item()
                
                # Display Result
                if prediction == 'Real':
                    st.success(f"**Prediction: {prediction}**")
                else:
                    st.error(f"**Prediction: {prediction}**")
                    
                st.metric("Confidence Score", f"{confidence:.2%}")
                
                # Detailed Probs
                st.write("---")
                st.write("Class Probabilities:")
                st.progress(int(probs[0][1].item() * 100), text=f"Real: {probs[0][1].item():.2%}")
                st.progress(int(probs[0][0].item() * 100), text=f"Fake: {probs[0][0].item():.2%}")
        else:
            st.error("Model could not be loaded.")

# Sidebar Info
st.sidebar.title("About")
st.sidebar.info(
    "This app uses a ResNet18 model trained to distinguish between "
    "computer-generated (fake) and real images."
)
