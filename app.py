import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import os
import sys
import time


# Add src to path to import modules
# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

import config
from src.model import get_model

# Page Config
st.set_page_config(
    page_title="Glitch in the Matrix | Fake vs Real",
    page_icon="👁️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        font-weight: 700;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #333;
        text-align: center;
        margin-bottom: 2rem;
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: white;
        color: #4f4f4f;
        text-align: center;
        padding: 5px;
        font-size: 0.8rem;
        border-top: 1px solid #e6e6e6;
        z-index: 100;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3rem;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<p class="main-header">👁️ Glitch in the Matrix</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Advanced AI to distinguish between Real and Synthetic Images</p>', unsafe_allow_html=True)

# Load Model (Cached)
# @st.cache_resource
def load_classifier_model():
    # Attempt to load without pretrained first to avoid torch.load crash in Streamlit
    try:
        model = get_model(pretrained=False) # Use random initialization if pretrained fails
        # Verify if we can load weights...
    except Exception:
        model = get_model(pretrained=False)
    model_path = os.path.join(config.MODEL_SAVE_DIR, "best_model.pth")
    
    if os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
            return model
        except Exception as e:
            st.error(f"Error loading model: {e}")
            return None
    else:
        st.warning("⚠️ No trained model found! Using random weights for demonstration.")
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

# Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 1. Upload Image")
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Image', use_column_width=True)

with col2:
    st.markdown("### 2. Analysis")
    if uploaded_file is not None:
        if st.button('Analyze Image', key='predict_btn'):
            if model:
                with st.spinner('🔍 Scanning neural patterns...'):
                    # Artificial delay for effect
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(0.01)
                        progress_bar.progress(i + 1)
                    
                    # Prepare image
                    img_tensor = process_image(image)
                    
                    # Predict
                    model.eval()
                    with torch.no_grad():
                        outputs = model(img_tensor)
                        probs = torch.nn.functional.softmax(outputs, dim=1)
                        _, preds = torch.max(outputs, 1)
                    
                    # Classes
                    # 0: Fake, 1: Real (Based on folder structure)
                    class_names = ['Fake', 'Real']
                    prediction = class_names[preds.item()]
                    confidence = probs[0][preds.item()].item()
                    
                    # Clear progress bar
                    progress_bar.empty()
                    
                    # Display Result
                    st.divider()
                    if prediction == 'Real':
                        st.balloons()
                        st.success(f"## ✅ It's REAL")
                        st.write(f"Confidence: **{confidence:.2%}**")
                        st.markdown("The AI believes this image captures a genuine moment from reality.")
                    else:
                        st.error(f"## 🤖 It's FAKE")
                        st.write(f"Confidence: **{confidence:.2%}**")
                        st.markdown("The AI detects synthetic patterns indicative of a generated image.")
                    
                    # Metrics
                    st.write("---")
                    st.write("### Model Confidence")
                    real_prob = probs[0][1].item()
                    fake_prob = probs[0][0].item()
                    
                    st.write(f"Real: {real_prob:.1%}")
                    st.progress(real_prob)
                    
                    st.write(f"Fake: {fake_prob:.1%}")
                    st.progress(fake_prob)

            else:
                st.error("Model could not be loaded.")
    else:
        st.info("Please upload an image to begin analysis.")

# Sidebar Info
st.sidebar.title("About Project")
st.sidebar.info(
    """
    **Glitch in the Matrix** uses a ResNet18 neural network 
    trained to detect deepfakes and AI-generated imagery.
    
    **How it works:**
    1. The model analyzes pixel artifacts.
    2. It looks for inconsistencies in lighting and texture.
    3. It outputs a probability score for Real vs Fake.
    """
)
st.sidebar.write("---")
st.sidebar.write("Dataset: CIFAKE / user provided")
st.sidebar.write(f"Device: `{config.DEVICE}`")

# Footer
st.markdown('<div class="footer">Built with 💻 & ☕ by <b>Ankush Kumar Singh</b></div>', unsafe_allow_html=True)
