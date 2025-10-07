from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader

# Define image transformations with resizing to 512x512
transform = transforms.Compose([
    transforms.Resize((512, 512)),     # Resize to 512x512
    transforms.ToTensor(),             # Convert PIL image to tensor
    transforms.Normalize(              # Normalize with ImageNet mean/std
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load dataset from folder
data_dir = './kolam_organized'  # Replace with relative path to your dataset folder

# Create dataset
dataset = ImageFolder(root=data_dir, transform=transform)

# Split into train and validation (80-20 split)
from torch.utils.data import random_split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
