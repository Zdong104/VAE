import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import json
import pickle
from datetime import datetime

from vae_model import create_vae_model
from data_utils import get_mnist_binary_data
from vae_gradient_utils import (
    compute_rank1_coeff_and_mean_vae,
    compute_param_scores_vae,
    empirical_fisher_dense,
    compute_fisher_approximations
)

def load_trained_model(checkpoint_path, config):
    """Load trained VAE model from checkpoint"""
    model = create_vae_model(
        latent_dim=config['latent_dim'],
        block_out_channels=config['block_out_channels'],
        down_block_types=config['down_block_types'],
        up_block_types=config['up_block_types'],
        norm_num_groups=config['norm_num_groups'],
        num_classes=config['num_classes']
    )
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    return model

def print_model_info(model):
    """Print detailed model information and memory estimates"""
    print("\n" + "="*60)
    print("MODEL INFORMATION")
    print("="*60)
    
    total_params = 0
    trainable_params = 0
    
    print(f"{'Layer':<30} {'Shape':<20} {'Params':<10} {'Trainable':<10}")
    print("-" * 70)
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        if param.requires_grad:
            trainable_params += param_count
            trainable = "Yes"
        else:
            trainable = "No"
        
        print(f"{name:<30} {str(list(param.shape)):<20} {param_count:<10,} {trainable:<10}")
    
    print("-" * 70)
    print(f"{'TOTAL':<30} {'':<20} {total_params:<10,} {trainable_params:<10,}")
    
    # Calculate memory usage
    param_memory_mb = total_params * 4 / (1024 * 1024)  # 4 bytes per float32
    fisher_memory_gb = (trainable_params ** 2) * 4 / (1024**3)
    
    print(f"\nMemory Usage:")
    print(f"  Model parameters: {param_memory_mb:.2f} MB")
    print(f"  Fisher matrix (if computed): {fisher_memory_gb:.2f} GB")
    
    if fisher_memory_gb > 1.0:
        print(f"  ⚠ WARNING: Fisher matrix will be very large!")
        print(f"  ⚠ Consider using CPU or reducing model size")
    
    print("="*60)
    
    return total_params, trainable_params

def compute_all_quantities(
    model,
    loaders_by_class,
    device,
    target_class=0,
    max_samples=1000,  # Limit samples for computational efficiency
    beta=1.0,
    save_dir="./analysis_results"
):
    """
    Compute all required quantities: mu, c, F_diag, param_scores, Fisher
    
    Returns:
        Dictionary containing all computed quantities
    """
    
    print(f"Computing quantities for class {target_class}...")
    print(f"Max samples: {max_samples}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Print model information first
    total_params, trainable_params = print_model_info(model)
    
    # 1. Compute mu, c, F_diag
    print("Computing mu, c, F_diag...")
    c_star, mu, F_diag = compute_rank1_coeff_and_mean_vae(
        model=model,
        loaders_by_class=loaders_by_class,
        device=device,
        target_class=target_class,
        max_samples=max_samples,
        beta=beta
    )
    
    print(f"mu shape: {mu.shape}")
    print(f"c_star: {c_star.item():.6f}")
    print(f"F_diag shape: {F_diag.shape}")
    
    # 2. Compute param_scores
    print("Computing param_scores...")
    param_scores = compute_param_scores_vae(
        model=model,
        loaders_by_class=loaders_by_class,
        device=device,
        target_class=target_class,
        max_samples=max_samples,
        beta=beta
    )
    
    print(f"param_scores shape: {param_scores.shape}")
    
    # 3. Compute Fisher matrix with memory management
    print("Computing Fisher matrix...")
    
    # Check if Fisher matrix will be too large
    D = param_scores.shape[1]
    fisher_size_gb = (D ** 2) * 4 / (1024**3)
    
    print(f"Fisher matrix will be {fisher_size_gb:.2f} GB")
    
    if fisher_size_gb > 1.0:  # If larger than 1GB, use CPU
        print(f"⚠ Fisher matrix too large ({fisher_size_gb:.2f} GB), using CPU for computation")
        # Move to CPU for Fisher computation
        param_scores_cpu = param_scores.cpu()
        Fisher = empirical_fisher_dense(param_scores_cpu).cpu()
        mu_cpu = mu.cpu()
        c_star_cpu = c_star.cpu()
        
        print("Computing Fisher approximations on CPU...")
        fisher_results = compute_fisher_approximations(Fisher, mu_cpu, c_star_cpu)
        
        # Move results back to original device for consistency
        Fisher = Fisher.to(device)
        mu = mu_cpu.to(device)
        c_star = c_star_cpu.to(device)
    else:
        print("Computing Fisher matrix on GPU...")
        Fisher = empirical_fisher_dense(param_scores)
        fisher_results = compute_fisher_approximations(Fisher, mu, c_star)
    
    print(f"Fisher matrix shape: {Fisher.shape}")
    
    # 4. Compute Fisher approximations and errors
    print("Computing Fisher approximations...")
    
    # Compile results
    results = {
        'mu': mu.cpu(),
        'c_star': c_star.cpu(),
        'F_diag': F_diag.cpu(),
        'param_scores': param_scores.cpu(),
        'Fisher': Fisher.cpu(),
        'fisher_approximations': fisher_results,
        'metadata': {
            'target_class': target_class,
            'max_samples': max_samples,
            'beta': beta,
            'mu_shape': mu.shape,
            'param_scores_shape': param_scores.shape,
            'fisher_shape': Fisher.shape,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'fisher_memory_gb': fisher_size_gb,
            'computation_time': datetime.now().isoformat()
        }
    }
    
    # Save results
    print("Saving results...")
    torch.save(results, os.path.join(save_dir, f'vae_analysis_class_{target_class}.pth'))
    
    # Save as pickle for easier access
    with open(os.path.join(save_dir, f'vae_analysis_class_{target_class}.pkl'), 'wb') as f:
        pickle.dump(results, f)
    
    return results

def visualize_results(results, save_dir="./analysis_results"):
    """Visualize the analysis results"""
    
    mu = results['mu']
    c_star = results['c_star']
    F_diag = results['F_diag']
    Fisher = results['Fisher']
    fisher_results = results['fisher_approximations']
    
    # Create visualization directory
    vis_dir = os.path.join(save_dir, "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    
    # 1. Plot mu distribution
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 3, 1)
    plt.hist(mu.numpy(), bins=50, alpha=0.7, color='blue')
    plt.title('Distribution of μ (Mean Gradient)')
    plt.xlabel('Gradient Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # 2. Plot F_diag distribution
    plt.subplot(2, 3, 2)
    plt.hist(F_diag.numpy(), bins=50, alpha=0.7, color='green')
    plt.title('Distribution of F_diag')
    plt.xlabel('Diagonal Value')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)
    
    # 3. Plot Fisher matrix heatmap (small subset for visibility)
    plt.subplot(2, 3, 3)
    subset_size = min(100, Fisher.shape[0])
    fisher_subset = Fisher[:subset_size, :subset_size]
    sns.heatmap(fisher_subset.numpy(), cmap='viridis', cbar=True)
    plt.title(f'Fisher Matrix (First {subset_size}x{subset_size})')
    
    # 4. Plot Fisher diagonal vs F_diag
    plt.subplot(2, 3, 4)
    fisher_diag = torch.diag(Fisher)
    plt.scatter(F_diag.numpy(), fisher_diag.numpy(), alpha=0.6, s=1)
    plt.plot([F_diag.min(), F_diag.max()], [F_diag.min(), F_diag.max()], 'r--', alpha=0.8)
    plt.xlabel('F_diag')
    plt.ylabel('Fisher Diagonal')
    plt.title('F_diag vs Fisher Diagonal')
    plt.grid(True, alpha=0.3)
    
    # 5. Plot approximation errors
    plt.subplot(2, 3, 5)
    errors = [
        fisher_results['err_diag'],
        fisher_results['err_r1_score'],
        fisher_results['err_r1_optimal']
    ]
    labels = ['Diagonal', 'Rank-1 Score', 'Rank-1 Optimal']
    colors = ['red', 'orange', 'green']
    
    bars = plt.bar(labels, errors, color=colors, alpha=0.7)
    plt.title('Fisher Approximation Errors')
    plt.ylabel('Error (Frobenius Norm)')
    plt.xticks(rotation=45)
    
    # Add error values on bars
    for bar, error in zip(bars, errors):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(errors)*0.01,
                f'{error:.2e}', ha='center', va='bottom', fontsize=8)
    
    # 6. Plot c_star value
    plt.subplot(2, 3, 6)
    plt.bar(['c*'], [c_star.item()], color='purple', alpha=0.7)
    plt.title('Optimal Rank-1 Coefficient (c*)')
    plt.ylabel('Value')
    plt.text(0, c_star.item() + c_star.item()*0.01, f'{c_star.item():.6f}', 
             ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(vis_dir, 'vae_analysis_summary.png'), dpi=150, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("VAE ANALYSIS SUMMARY")
    print("="*60)
    print(f"Target Class: {results['metadata']['target_class']}")
    print(f"Number of Samples: {results['metadata']['max_samples']}")
    print(f"Model Parameters: {results['metadata']['mu_shape'][0]:,}")
    print(f"Fisher Matrix Size: {results['metadata']['fisher_memory_gb']:.2f} GB")
    print(f"Optimal Rank-1 Coefficient (c*): {c_star.item():.6f}")
    print()
    print("Fisher Approximation Errors:")
    print(f"  Diagonal Error: {fisher_results['err_diag']:.2e}")
    print(f"  Rank-1 Score Error: {fisher_results['err_r1_score']:.2e}")
    print(f"  Rank-1 Optimal Error: {fisher_results['err_r1_optimal']:.2e}")
    print()
    print(f"μ Statistics:")
    print(f"  Mean: {mu.mean().item():.6f}")
    print(f"  Std: {mu.std().item():.6f}")
    print(f"  Min: {mu.min().item():.6f}")
    print(f"  Max: {mu.max().item():.6f}")
    print(f"  Norm: {torch.norm(mu).item():.6f}")
    print()
    print(f"F_diag Statistics:")
    print(f"  Mean: {F_diag.mean().item():.6f}")
    print(f"  Std: {F_diag.std().item():.6f}")
    print(f"  Min: {F_diag.min().item():.6f}")
    print(f"  Max: {F_diag.max().item():.6f}")
    print("="*60)

def main():
    # Configuration (should match training configuration)
    config = {
        'latent_dim': 128,
        'block_out_channels': (16, 16),
        'down_block_types': ("DownBlock2D", "DownBlock2D"),
        'up_block_types': ("UpBlock2D", "UpBlock2D"),
        'norm_num_groups': 8,
        'num_classes': 2,
        'learning_rate': 2e-4,
        'batch_size': 128,
        'target_classes': [0, 1],
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    # Analysis parameters
    analysis_config = {
        'target_class': 0,  # Only analyze class 0 as specified
        'max_samples': 500,  # Reduced for memory efficiency
        'beta': 1.0,  # VAE loss weight
        'checkpoint_path': './checkpoints/best_model.pth',  # Path to trained model
        'save_dir': './analysis_results'
    }
    
    print("VAE Analysis Configuration:")
    print(json.dumps(analysis_config, indent=2))
    print()
    
    # Set device
    device = torch.device(config['device'])
    print(f"Using device: {device}")
    
    # Load data
    print("Loading MNIST data...")
    loaders_by_class = get_mnist_binary_data(
        batch_size=config['batch_size'],
        target_classes=config['target_classes']
    )
    
    # Load trained model
    print(f"Loading trained model from {analysis_config['checkpoint_path']}...")
    if not os.path.exists(analysis_config['checkpoint_path']):
        print(f"Warning: Checkpoint not found at {analysis_config['checkpoint_path']}")
        print("Please train the model first using train_vae.py")
        return
    
    model = load_trained_model(analysis_config['checkpoint_path'], config)
    model = model.to(device)
    model.eval()
    
    # Compute all quantities
    results = compute_all_quantities(
        model=model,
        loaders_by_class=loaders_by_class,
        device=device,
        target_class=analysis_config['target_class'],
        max_samples=analysis_config['max_samples'],
        beta=analysis_config['beta'],
        save_dir=analysis_config['save_dir']
    )
    
    # Visualize results
    print("Creating visualizations...")
    visualize_results(results, analysis_config['save_dir'])
    
    print("Analysis completed!")
    print(f"Results saved to: {analysis_config['save_dir']}")

if __name__ == "__main__":
    main()