"""
The key changes I made to fix the memory issues:
Much smaller model configuration:
latent_dim=8 (instead of 64)
block_out_channels=(2,) (only one block, minimal channels)
norm_num_groups=2 (smaller)
Smaller batch sizes:
Data loading: batch_size=16 (instead of 32)
Model testing: batch_size=2 (instead of 4)
Gradient computation: max_samples=5 (instead of 10)
Memory-aware Fisher computation:
Estimates Fisher matrix size before computation
Automatically switches to CPU if Fisher matrix would be too large
Provides warnings about memory usage
Better error handling:
More detailed error messages
Memory size estimation and warnings
This configuration should result in a model with only ~1,000-2,000 parameters, making the Fisher matrix only a few MB instead of 10+ GB, which should fit
"""


#!/usr/bin/env python3
"""
Test script to verify the VAE setup and basic functionality.
Run this before training to ensure everything is working correctly.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

# Import our modules
from vae_model import create_vae_model, vae_loss
from data_utils import get_mnist_binary_data, get_class_statistics, visualize_samples
from vae_gradient_utils import (
    compute_rank1_coeff_and_mean_vae,
    compute_param_scores_vae,
    empirical_fisher_dense,
    compute_fisher_approximations
)

def test_imports():
    """Test that all imports work correctly"""
    print("Testing imports...")
    try:
        import torch
        import torchvision
        import numpy as np
        import matplotlib.pyplot as plt
        import seaborn as sns
        from tqdm import tqdm
        print("✓ All external imports successful")
        
        from vae_model import create_vae_model, vae_loss
        from data_utils import get_mnist_binary_data
        from vae_gradient_utils import compute_rank1_coeff_and_mean_vae
        print("✓ All local imports successful")
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    
    return True

def test_device():
    """Test CUDA availability"""
    print("\nTesting device...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name()}")
        print(f"✓ CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠ CUDA not available, using CPU (will be slower)")
    
    return device

def test_data_loading():
    """Test data loading functionality"""
    print("\nTesting data loading...")
    try:
        # Load data with small batch size for testing
        loaders_by_class = get_mnist_binary_data(
            batch_size=16,  # Smaller batch size
            target_classes=[0, 1]
        )
        
        print("✓ Data loading successful")
        get_class_statistics(loaders_by_class)
        
        # Test getting a batch
        train_loader = loaders_by_class[0]['train']
        images, labels = next(iter(train_loader))
        print(f"✓ Batch shape: {images.shape}, labels shape: {labels.shape}")
        print(f"✓ Image range: [{images.min():.3f}, {images.max():.3f}]")
        
        return loaders_by_class
        
    except Exception as e:
        print(f"✗ Data loading error: {e}")
        return None

def test_model_creation(device, loaders_by_class):
    """Test VAE model creation and forward pass"""
    print("\nTesting model creation...")
    try:
        # Create model with minimal configuration for testing
        model = create_vae_model(
            latent_dim=8,  # Very small latent space
            block_out_channels=(2,),  # Only one block, minimal channels
            down_block_types=("DownBlock2D",),
            up_block_types=("UpBlock2D",),
            norm_num_groups=2,
            num_classes=2
        )
        
        model = model.to(device)
        print("✓ Model creation successful")
        
        # Test forward pass with real MNIST data
        batch_size = 2  # Smaller batch size
        train_loader = loaders_by_class[0]['train']
        images, labels = next(iter(train_loader))
        images = images[:batch_size].to(device)
        labels = labels[:batch_size].to(device)
        
        model.eval()
        with torch.no_grad():
            recon_x, mu, logvar = model(images, labels)
        
        print(f"✓ Forward pass successful")
        print(f"  Input shape: {images.shape}")
        print(f"  Input range: [{images.min().item():.3f}, {images.max().item():.3f}]")
        print(f"  Output shape: {recon_x.shape}")
        print(f"  Output range: [{recon_x.min().item():.3f}, {recon_x.max().item():.3f}]")
        print(f"  Mu shape: {mu.shape}")
        print(f"  Logvar shape: {logvar.shape}")
        
        # Test loss computation
        loss = vae_loss(recon_x, images, mu, logvar, beta=1.0)
        print(f"✓ Loss computation successful: {loss.item():.4f}")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"✓ Total parameters: {total_params:,}")
        print(f"✓ Trainable parameters: {trainable_params:,}")
        
        # Estimate Fisher matrix size
        fisher_size_gb = (trainable_params ** 2) * 4 / (1024**3)
        print(f"✓ Estimated Fisher matrix size: {fisher_size_gb:.2f} GB")
        
        if fisher_size_gb > 1.0:
            print("⚠ Warning: Fisher matrix will be large, consider using CPU or smaller model")
        
        return model
        
    except Exception as e:
        print(f"✗ Model creation error: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_gradient_computation(model, loaders_by_class, device):
    """Test gradient computation functions"""
    print("\nTesting gradient computation...")
    try:
        # Test with very small number of samples
        max_samples = 5  # Much smaller sample size
        
        # Test rank-1 coefficient computation
        print("Testing rank-1 coefficient computation...")
        c_star, mu, F_diag = compute_rank1_coeff_and_mean_vae(
            model=model,
            loaders_by_class=loaders_by_class,
            device=device,
            target_class=0,
            max_samples=max_samples,
            beta=1.0
        )
        
        print(f"✓ Rank-1 computation successful")
        print(f"  c_star: {c_star.item():.6f}")
        print(f"  mu shape: {mu.shape}")
        print(f"  F_diag shape: {F_diag.shape}")
        
        # Test param_scores computation
        print("Testing param_scores computation...")
        param_scores = compute_param_scores_vae(
            model=model,
            loaders_by_class=loaders_by_class,
            device=device,
            target_class=0,
            max_samples=max_samples,
            beta=1.0
        )
        
        print(f"✓ Param_scores computation successful")
        print(f"  param_scores shape: {param_scores.shape}")
        
        # Check if Fisher matrix will be too large
        D = param_scores.shape[1]
        fisher_size_gb = (D ** 2) * 4 / (1024**3)
        
        if fisher_size_gb > 0.5:  # If larger than 500MB, use CPU
            print(f"⚠ Fisher matrix will be {fisher_size_gb:.2f} GB, using CPU for computation")
            # Move to CPU for Fisher computation
            param_scores_cpu = param_scores.cpu()
            Fisher = empirical_fisher_dense(param_scores_cpu).cpu()
            mu_cpu = mu.cpu()
            c_star_cpu = c_star.cpu()
            
            print("Testing Fisher matrix computation on CPU...")
            fisher_results = compute_fisher_approximations(Fisher, mu_cpu, c_star_cpu)
        else:
            print("Testing Fisher matrix computation on GPU...")
            Fisher = empirical_fisher_dense(param_scores)
            fisher_results = compute_fisher_approximations(Fisher, mu, c_star)
        
        print(f"✓ Fisher matrix computation successful")
        print(f"  Fisher shape: {Fisher.shape}")
        
        # Test Fisher approximations
        print("Testing Fisher approximations...")
        print(f"✓ Fisher approximations successful")
        print(f"  Diagonal error: {fisher_results['err_diag']:.2e}")
        print(f"  Rank-1 score error: {fisher_results['err_r1_score']:.2e}")
        print(f"  Rank-1 optimal error: {fisher_results['err_r1_optimal']:.2e}")
        
        return True
        
    except Exception as e:
        print(f"✗ Gradient computation error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_visualization():
    """Test visualization functionality"""
    print("\nTesting visualization...")
    try:
        # Create sample data
        loaders_by_class = get_mnist_binary_data(
            batch_size=32,
            target_classes=[0, 1]
        )
        
        # Test sample visualization
        visualize_samples(loaders_by_class, num_samples=3)
        print("✓ Sample visualization successful")
        
        # Clean up
        if os.path.exists('mnist_samples.png'):
            os.remove('mnist_samples.png')
            print("✓ Cleanup successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization error: {e}")
        return False

def main():
    """Run all tests"""
    print("="*60)
    print("VAE SETUP TEST")
    print("="*60)
    
    # Test imports
    if not test_imports():
        print("✗ Import test failed. Please check dependencies.")
        return False
    
    # Test device
    device = test_device()
    
    # Test data loading
    loaders_by_class = test_data_loading()
    if loaders_by_class is None:
        print("✗ Data loading test failed.")
        return False
    
    # Test model creation
    model = test_model_creation(device, loaders_by_class)
    if model is None:
        print("✗ Model creation test failed.")
        return False
    
    # Test gradient computation
    if not test_gradient_computation(model, loaders_by_class, device):
        print("✗ Gradient computation test failed.")
        return False
    
    # Test visualization
    if not test_visualization():
        print("✗ Visualization test failed.")
        return False
    
    print("\n" + "="*60)
    print("✓ ALL TESTS PASSED!")
    print("✓ Setup is ready for training and analysis.")
    print("="*60)
    
    print("\nNext steps:")
    print("1. Run: python train_vae.py")
    print("2. Run: python analyze_vae.py")
    
    return True

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)