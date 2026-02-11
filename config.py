import os

# Base Directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data Directories
# Explicitly pointing to the user's existing data path
DATA_ROOT = "d:/fake_vs_real/Data Set 1/Data Set 1"
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR = os.path.join(DATA_ROOT, "validation")
TEST_DIR = os.path.join(DATA_ROOT, "test")

# Model Saving
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# Hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_EPOCHS = 10
NUM_CLASSES = 2  # Fake vs Real
IMAGE_SIZE = (224, 224)  # ResNet uses 224x224
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
import torch
if torch.cuda.is_available():
    DEVICE = "cuda"

# Random Seed
SEED = 42
