import os
import sys
import torch

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

try:
    import config
    print("Config imported successfully.")
except Exception as e:
    print(f"Error importing config: {e}")

try:
    from src.model import get_model
    print("Model module imported successfully.")
except Exception as e:
    print(f"Error importing model module: {e}")

try:
    print("Attempting to initialize model...")
    model = get_model()
    print("Model initialized successfully.")
    print(model)
except Exception as e:
    print(f"Error initializing model: {e}")
    import traceback
    traceback.print_exc()
