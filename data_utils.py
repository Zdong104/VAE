import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import numpy as np
from typing import Dict, List

def get_mnist_binary_data(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    target_classes: List[int] = [0, 1]
) -> Dict[int, DataLoader]:
    """
    Load MNIST data with only specified classes (0 and 1 by default).
    
    Returns:
        Dictionary mapping class_id -> DataLoader for that class
    """
    
    # Define transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Normalize to [0, 1] for VAE
    ])
    
    # Load full MNIST dataset
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    
    # Filter for target classes
    def filter_by_class(dataset, target_classes):
        indices = []
        for i, (_, label) in enumerate(dataset):
            if label in target_classes:
                indices.append(i)
        return Subset(dataset, indices)
    
    train_filtered = filter_by_class(train_dataset, target_classes)
    test_filtered = filter_by_class(test_dataset, target_classes)
    
    # Create loaders by class
    loaders_by_class = {}
    
    for class_id in target_classes:
        # Filter data for this specific class
        train_indices = [i for i, (_, label) in enumerate(train_filtered.dataset) 
                        if label == class_id and i in train_filtered.indices]
        test_indices = [i for i, (_, label) in enumerate(test_filtered.dataset) 
                       if label == class_id and i in test_filtered.indices]
        
        train_subset = Subset(train_filtered.dataset, train_indices)
        test_subset = Subset(test_filtered.dataset, test_indices)
        
        train_loader = DataLoader(
            train_subset, 
            batch_size=batch_size, 
            shuffle=True, 
            num_workers=num_workers,
            pin_memory=True
        )
        
        test_loader = DataLoader(
            test_subset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True
        )
        
        loaders_by_class[class_id] = {
            'train': train_loader,
            'test': test_loader
        }
    
    return loaders_by_class

def get_class_statistics(loaders_by_class: Dict[int, Dict[str, DataLoader]]) -> None:
    """Print statistics about the data distribution"""
    print("Data Statistics:")
    print("-" * 50)
    
    for class_id, loaders in loaders_by_class.items():
        train_loader = loaders['train']
        test_loader = loaders['test']
        
        train_samples = len(train_loader.dataset)
        test_samples = len(test_loader.dataset)
        
        print(f"Class {class_id}:")
        print(f"  Train samples: {train_samples}")
        print(f"  Test samples: {test_samples}")
        print(f"  Total samples: {train_samples + test_samples}")
        print()

def visualize_samples(loaders_by_class: Dict[int, Dict[str, DataLoader]], num_samples: int = 5):
    """Visualize sample images from each class"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(len(loaders_by_class), num_samples, figsize=(15, 3 * len(loaders_by_class)))
    
    if len(loaders_by_class) == 1:
        axes = axes.reshape(1, -1)
    
    for i, (class_id, loaders) in enumerate(loaders_by_class.items()):
        train_loader = loaders['train']
        
        # Get samples from this class
        images, labels = next(iter(train_loader))
        
        for j in range(min(num_samples, len(images))):
            axes[i, j].imshow(images[j].squeeze(), cmap='gray')
            axes[i, j].set_title(f'Class {class_id}')
            axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.savefig('mnist_samples.png', dpi=150, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    # Test the data loading
    loaders = get_mnist_binary_data(batch_size=128)
    get_class_statistics(loaders)
    visualize_samples(loaders)

