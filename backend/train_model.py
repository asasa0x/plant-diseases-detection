import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.utils.data import DataLoader

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BACKEND_DIR, 'dataset')
MODELS_DIR = os.path.join(BACKEND_DIR, 'models')

def train_model():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    train_dir = os.path.join(DATASET_DIR, 'train')
    val_dir = os.path.join(DATASET_DIR, 'val')
    
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print(f"Dataset directories not found in {DATASET_DIR}. Cannot train.")
        return

    print("[*] Initializing PlantGuard AI EfficientNetB0 Training Pipeline...")
    
    # 1. Image Augmentation & 224x224 Resize & Normalization
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_dataset = datasets.ImageFolder(train_dir, train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, val_transforms)
    
    class_names = train_dataset.classes
    with open(os.path.join(MODELS_DIR, 'class_names.json'), 'w') as f:
        json.dump(class_names, f)
        
    print(f"Discovered {len(class_names)} classes.")
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. EfficientNetB0 Model & Fine-Tuning setup
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    # Freeze layers (optional, but often good for initial fine-tuning)
    for param in model.parameters():
        param.requires_grad = False
        
    # Replace final classification layer
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, len(class_names))
    model = model.to(device)

    # Loss function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001)

    total_epochs = 5
    start_epoch = 0
    best_acc = 0.0

    # Resume from checkpoint if it exists
    checkpoint_path = os.path.join(MODELS_DIR, 'plantguard_efficientnet.pth')
    if os.path.exists(checkpoint_path):
        print(f"[RESUME] Loading saved checkpoint: {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        start_epoch = 1  # Epoch 1 already completed
        best_acc = 0.7958  # Best val accuracy from Epoch 1
        print(f"Resuming from Epoch {start_epoch + 1}/{total_epochs}")
    else:
        print("[START] Starting Training Loop from scratch...")

    for epoch in range(start_epoch, total_epochs):
        print(f"Epoch {epoch+1}/{total_epochs}")
        model.train()
        running_loss = 0.0                                                                      
        running_corrects = 0        
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, preds = torch.max(outputs, 1)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
        epoch_loss = running_loss / len(train_dataset)
        epoch_acc = running_corrects.double() / len(train_dataset)
        print(f"Epoch {epoch+1}/{total_epochs} - Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == labels.data)
                
        val_epoch_loss = val_loss / len(val_dataset)
        val_epoch_acc = val_corrects.double() / len(val_dataset)
        print(f"Epoch {epoch+1}/{total_epochs} - Val Loss: {val_epoch_loss:.4f} Acc: {val_epoch_acc:.4f}")
        
        # Save best model
        if val_epoch_acc > best_acc:
            best_acc = val_epoch_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, 'plantguard_efficientnet.pth'))
            print("Best model saved!")

    print("[DONE] Training Complete.")
    print(f"Best Validation Accuracy: {best_acc:.4f}")

if __name__ == '__main__':
    train_model()
