# vision_dataset/finetune_dataset.py
# Comprehensive dataset loader for ViT-MoR fine-tuning tasks

import os
import tarfile
import urllib.request
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torchvision.datasets import ImageFolder, CIFAR10, CIFAR100, ImageNet
from PIL import Image
import numpy as np
from datasets import load_dataset
from huggingface_hub import login

# DALI imports with fallback (following existing structure)
try:
    import nvidia.dali as dali
    import nvidia.dali.fn as fn
    import nvidia.dali.types as types
    from nvidia.dali.plugin.pytorch import DALIGenericIterator
    DALI_AVAILABLE = True
except ImportError:
    DALI_AVAILABLE = False
    print("NVIDIA DALI not available. Using standard PyTorch data loading.")

login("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")  # replace with your actual token

# Dataset URLs and paths
DATASET_URLS = {
    'cifar10': None,  # Available through torchvision
    'cifar100': None,  # Available through torchvision
    'flowers102': 'https://www.robots.ox.ac.uk/~vgg/data/flowers/102/',
    'food101': None,  # Available through HuggingFace datasets
    'imagenette': "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
    'imagewoof': "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz",
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")

def get_finetune_transforms(image_size=224, dataset_name="cifar10", is_training=True):
    """
    Get dataset-specific transforms for fine-tuning
    """
    # Base normalization - use ImageNet stats for transfer learning
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    if is_training:
        if dataset_name.lower() in ['cifar10', 'cifar100']:
            # CIFAR-specific augmentations
            return transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            # General augmentations for other datasets
            return transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                normalize,
            ])
    else:
        # Validation/test transforms
        if dataset_name.lower() in ['cifar10', 'cifar100']:
            return transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            return transforms.Compose([
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ])


class CIFAR10Dataset(Dataset):
    """CIFAR-10 dataset wrapper"""
    
    def __init__(self, root: str, train: bool = True, image_size: int = 224):
        self.transform = get_finetune_transforms(image_size, "cifar10", is_training=train)
        self.dataset = CIFAR10(root=root, train=train, download=True, transform=self.transform)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}


class CIFAR100Dataset(Dataset):
    """CIFAR-100 dataset wrapper"""
    
    def __init__(self, root: str, train: bool = True, image_size: int = 224):
        self.transform = get_finetune_transforms(image_size, "cifar100", is_training=train)
        self.dataset = CIFAR100(root=root, train=train, download=True, transform=self.transform)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}


class Food101Dataset(Dataset):
    """Food-101 dataset from HuggingFace"""
    
    def __init__(self, split: str = "train", image_size: int = 224):
        self.image_size = image_size
        self.transform = get_finetune_transforms(image_size, "food101", is_training=(split == "train"))
        
        # Load from HuggingFace datasets
        self.dataset = load_dataset("food101", split=split)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = sample['image'].convert('RGB')  # Ensure RGB
        label = sample['label']
        
        image = self.transform(image)
        return {"pixel_values": image, "labels": torch.tensor(label, dtype=torch.long)}


class Flowers102Dataset(Dataset):
    """Oxford Flowers-102 dataset"""
    
    def __init__(self, split: str = "train", image_size: int = 224):
        self.image_size = image_size
        self.transform = get_finetune_transforms(image_size, "flowers102", is_training=(split == "train"))
        
        # Load from HuggingFace datasets
        self.dataset = load_dataset("nelorth/oxford-flowers102", split=split)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = sample['image'].convert('RGB')
        label = sample['label']
        
        image = self.transform(image)
        return {"pixel_values": image, "labels": torch.tensor(label, dtype=torch.long)}


def download_and_extract_imagenette(root: str):
    """Download and extract Imagenette dataset"""
    archive_path = os.path.join(root, "imagenette2-320.tgz")
    extract_path = os.path.join(root, "imagenette2-320")

    if os.path.isdir(extract_path):
        print(f"Imagenette dataset already exists at {extract_path}")
        return extract_path

    os.makedirs(root, exist_ok=True)

    if not os.path.isfile(archive_path):
        print(f"Downloading Imagenette dataset...")
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded / total_size * 100, 100)
            print(f"\rDownloading: {percent:.2f}%", end="", flush=True)
        urllib.request.urlretrieve(DATASET_URLS['imagenette'], archive_path, reporthook=show_progress)
        print("\nDownload completed.")

    print("Extracting dataset...")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=root)
    print("Extraction complete.")

    return extract_path


class ImagenetteDataset(Dataset):
    """Imagenette dataset (10-class subset of ImageNet)"""
    
    def __init__(self, root: str, split: str = "train", image_size: int = 224):
        base_dir = download_and_extract_imagenette(root)
        split_dir = "train" if split == "train" else "val"
        data_dir = os.path.join(base_dir, split_dir)
        
        if not os.path.isdir(data_dir):
            raise RuntimeError(f"Expected Imagenette split directory at {data_dir} not found.")
        
        self.transform = get_finetune_transforms(image_size, "imagenette", is_training=(split == "train"))
        self.dataset = ImageFolder(root=data_dir, transform=self.transform)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}


class CustomImageFolderDataset(Dataset):
    """
    Custom dataset loader for ImageFolder structure
    Expected structure:
    root/
      class1/
        img1.jpg
        img2.jpg
      class2/
        img1.jpg
        img2.jpg
    """
    
    def __init__(self, root: str, image_size: int = 224, is_training: bool = True):
        if not os.path.isdir(root):
            raise RuntimeError(f"Dataset directory not found: {root}")
        
        self.transform = get_finetune_transforms(image_size, "custom", is_training=is_training)
        self.dataset = ImageFolder(root=root, transform=self.transform)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        return {"pixel_values": img, "labels": torch.tensor(label, dtype=torch.long)}


def load_finetune_dataset_from_config(cfg):
    """
    Load fine-tuning datasets based on configuration
    
    Returns:
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset (can be None)
    """
    dataset_name = cfg.dataset.lower()
    image_size = cfg.get('image_size', 224)
    root = os.path.join(DATA_DIR, dataset_name)
    
    print(f"Loading fine-tuning dataset: {dataset_name}")
    print(f"Image size: {image_size}")
    print(f"Data directory: {root}")
    
    # Load datasets based on type
    if dataset_name == "cifar10":
        train_ds = CIFAR10Dataset(root=root, train=True, image_size=image_size)
        eval_ds = CIFAR10Dataset(root=root, train=False, image_size=image_size)
        
    elif dataset_name == "cifar100":
        train_ds = CIFAR100Dataset(root=root, train=True, image_size=image_size)
        eval_ds = CIFAR100Dataset(root=root, train=False, image_size=image_size)
        
    elif dataset_name == "food101":
        train_ds = Food101Dataset(split="train", image_size=image_size)
        eval_ds = Food101Dataset(split="validation", image_size=image_size)
        
    elif dataset_name == "flowers102":
        train_ds = Flowers102Dataset(split="train", image_size=image_size)
        eval_ds = Flowers102Dataset(split="test", image_size=image_size)
        
    elif dataset_name == "imagenette":
        train_ds = ImagenetteDataset(root=root, split="train", image_size=image_size)
        eval_ds = ImagenetteDataset(root=root, split="val", image_size=image_size)
        
    elif dataset_name == "custom":
        # Custom dataset from ImageFolder structure
        train_root = cfg.get('train_data_path', os.path.join(root, 'train'))
        eval_root = cfg.get('eval_data_path', os.path.join(root, 'val'))
        
        train_ds = CustomImageFolderDataset(root=train_root, image_size=image_size, is_training=True)
        eval_ds = CustomImageFolderDataset(root=eval_root, image_size=image_size, is_training=False) if os.path.exists(eval_root) else None
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Print dataset info
    print(f"Dataset loaded successfully:")
    print(f"  Training samples: {len(train_ds)}")
    if eval_ds:
        print(f"  Evaluation samples: {len(eval_ds)}")
        # Check if we have the same number of classes
        if hasattr(train_ds.dataset, 'classes') and hasattr(eval_ds.dataset, 'classes'):
            print(f"  Number of classes: {len(train_ds.dataset.classes)}")
            print(f"  Classes: {train_ds.dataset.classes}")
    else:
        print(f"  No evaluation dataset")
    
    return train_ds, eval_ds


# Dataset information helper
def get_dataset_info(dataset_name: str) -> dict:
    """Get dataset information for configuration"""
    
    dataset_info = {
        'cifar10': {
            'num_classes': 10,
            'image_size': 224,  # Resized for ViT
            'classes': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        },
        'cifar100': {
            'num_classes': 100,
            'image_size': 224,
            'classes': None  # Too many to list
        },
        'food101': {
            'num_classes': 101,
            'image_size': 224,
            'classes': None  # Food categories
        },
        'flowers102': {
            'num_classes': 102,
            'image_size': 224,
            'classes': None  # Flower species
        },
        'imagenette': {
            'num_classes': 10,
            'image_size': 224,
            'classes': ['tench', 'English springer', 'cassette player', 'chain saw', 'church', 
                       'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute']
        },
    }
    
    return dataset_info.get(dataset_name.lower(), {
        'num_classes': None,
        'image_size': 224,
        'classes': None
    })