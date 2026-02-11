import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
try:
    import config
except ImportError:
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config

def get_transforms(phase='train'):
    if phase == 'train':
        return transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

def get_dataloaders():
    # Training Data
    if os.path.exists(config.TRAIN_DIR):
        train_dataset = datasets.ImageFolder(config.TRAIN_DIR, transform=get_transforms('train'))
        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=4)
    else:
        print(f"Warning: Train directory not found at {config.TRAIN_DIR}")
        train_loader = None
        train_dataset = None

    # Validation Data
    val_loader = None
    if os.path.exists(config.VAL_DIR):
        val_dataset = datasets.ImageFolder(config.VAL_DIR, transform=get_transforms('val'))
        val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Test Data
    test_loader = None
    if os.path.exists(config.TEST_DIR):
        test_dataset = datasets.ImageFolder(config.TEST_DIR, transform=get_transforms('test'))
        test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=4)
        
    return train_loader, val_loader, test_loader, train_dataset.class_to_idx if train_dataset else None

if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    if train_loader:
        print(f"Training batches: {len(train_loader)}")
        print(f"Classes: {classes}")
    
