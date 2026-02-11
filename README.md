# Fake vs Real Image Classification

## Project Overview
This project implements a binary image classifier to distinguish between "Fake" and "Real" images using a ResNet model.

## Setup

1.  **Clone or setup the repository**:
    Ensure the project files are in place.

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Data Location**:
    The dataset is expected to be at `d:/fake_vs_real/Data Set 1/Data Set 1`.
    The directory structure should be:
    *   `train/` (with 'fake' and 'real' subdirectories)
    *   `validation/` (optional)
    *   `test/` (with 'fake' and 'real' subdirectories)

## Usage

### Training
To train the model:
```bash
python src/train.py
```
This will save the best model to the `models/` directory.

### Evaluation
To evaluate the model on the test set:
```bash
python src/evaluate.py
```

## Configuration
Hyperparameters and paths can be modified in `config.py`.
