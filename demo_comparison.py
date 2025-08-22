#!/usr/bin/env python3
"""
Demo script showing the key differences between DDPM and VAE approaches
for gradient computation and Fisher matrix analysis.
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from vae_model import create_vae_model, vae_loss
from data_utils import get_mnist_binary_data

def demo_ddpm_vs_vae_gradients():
    """Demonstrate the key differences in gradient computation between DDPM and VAE"""
    
    print("="*80)
    print("DDPM vs VAE GRADIENT COMPUTATION DEMO")
    print("="*80)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load a small amount of data
    loaders_by_class = get_mnist_binary_data(batch_size=32, target_classes=[0, 1])
    train_loader = loaders_by_class[0]['train']
    
    # Create VAE model
    model = create_vae_model(
        latent_dim=64,
        block_out_channels=(8, 8),
        down_block_types=("DownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "UpBlock2D"),
        norm_num_groups=4,
        num_classes=2
    ).to(device)
    
    # Get a single sample
    images, labels = next(iter(train_loader))
    img = images[0:1].to(device)  # Single image
    label = labels[0:1].to(device)
    
    print(f"\nSample image shape: {img.shape}")
    print(f"Sample label: {label.item()}")
    
    # ============================================================================
    # DDPM APPROACH (from your original code)
    # ============================================================================
    print("\n" + "-"*60)
    print("DDPM APPROACH")
    print("-"*60)
    
    print("DDPM forward pass:")
    print("1. Add noise to image: noisy_x = scheduler.add_noise(img, noise, t)")
    print("2. Predict noise: pred_noise = unet(noisy_x, t, label)")
    print("3. Loss: F.mse_loss(pred_noise, noise)")
    print("4. Gradient computation: loss.backward()")
    
    # Simulate DDPM-like computation
    print("\nSimulated DDPM computation:")
    
    # Simulate noise addition (DDPM specific)
    t = torch.tensor([500], device=device)  # Timestep
    noise = torch.randn_like(img, device=device)
    # In DDPM: noisy_x = scheduler.add_noise(img, noise, t)
    # For demo, we'll simulate this
    noisy_x = img + 0.1 * noise  # Simplified noise addition
    
    # Simulate UNet prediction (DDPM specific)
    # In DDPM: pred_noise = unet(noisy_x, t, label)
    # For demo, we'll use our VAE encoder as a proxy
    model.eval()
    with torch.no_grad():
        # Use VAE encoder to simulate UNet prediction
        mu, logvar = model.encode(noisy_x, label)
        pred_noise = mu.view_as(noise)  # Reshape to match noise
    
    # DDPM loss
    ddpm_loss = F.mse_loss(pred_noise, noise)
    print(f"DDPM Loss: {ddpm_loss.item():.6f}")
    
    # DDPM gradient computation
    model.zero_grad()
    ddpm_loss.backward()
    
    # Collect DDPM gradients
    ddpm_grads = []
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            ddpm_grads.append(p.grad.reshape(-1))
    ddpm_grad_vec = torch.cat(ddpm_grads)
    print(f"DDPM gradient norm: {torch.norm(ddpm_grad_vec).item():.6f}")
    
    # ============================================================================
    # VAE APPROACH (our implementation)
    # ============================================================================
    print("\n" + "-"*60)
    print("VAE APPROACH")
    print("-"*60)
    
    print("VAE forward pass:")
    print("1. Encode: mu, logvar = model.encode(img, label)")
    print("2. Reparameterize: z = mu + eps * std")
    print("3. Decode: recon_x = model.decode(z, label)")
    print("4. Loss: vae_loss(recon_x, img, mu, logvar)")
    print("5. Gradient computation: loss.backward()")
    
    # VAE computation
    print("\nVAE computation:")
    
    model.zero_grad()
    
    # VAE forward pass
    recon_x, mu, logvar = model(img, label)
    
    # VAE loss
    vae_loss_val = vae_loss(recon_x, img, mu, logvar, beta=1.0)
    print(f"VAE Loss: {vae_loss_val.item():.6f}")
    
    # VAE gradient computation
    vae_loss_val.backward()
    
    # Collect VAE gradients
    vae_grads = []
    for p in model.parameters():
        if p.requires_grad and p.grad is not None:
            vae_grads.append(p.grad.reshape(-1))
    vae_grad_vec = torch.cat(vae_grads)
    print(f"VAE gradient norm: {torch.norm(vae_grad_vec).item():.6f}")
    
    # ============================================================================
    # COMPARISON
    # ============================================================================
    print("\n" + "-"*60)
    print("COMPARISON")
    print("-"*60)
    
    print("Key Differences:")
    print("1. Forward Pass:")
    print("   - DDPM: Predicts noise given noisy image and timestep")
    print("   - VAE: Reconstructs original image through latent space")
    
    print("\n2. Loss Function:")
    print("   - DDPM: MSE between predicted and actual noise")
    print("   - VAE: Reconstruction loss + KL divergence")
    
    print("\n3. Gradient Computation:")
    print("   - DDPM: Gradients w.r.t. noise prediction")
    print("   - VAE: Gradients w.r.t. reconstruction and latent space")
    
    print("\n4. Model Architecture:")
    print("   - DDPM: UNet with timestep conditioning")
    print("   - VAE: Encoder-Decoder with class conditioning")
    
    # Compare gradient statistics
    print(f"\nGradient Statistics:")
    print(f"DDPM gradient mean: {ddpm_grad_vec.mean().item():.6f}")
    print(f"VAE gradient mean: {vae_grad_vec.mean().item():.6f}")
    print(f"DDPM gradient std: {ddpm_grad_vec.std().item():.6f}")
    print(f"VAE gradient std: {vae_grad_vec.std().item():.6f}")
    
    # Compute correlation between gradients
    correlation = torch.corrcoef(torch.stack([ddpm_grad_vec, vae_grad_vec]))[0, 1].item()
    print(f"Gradient correlation: {correlation:.6f}")
    
    return {
        'ddpm_grad_vec': ddpm_grad_vec.cpu(),
        'vae_grad_vec': vae_grad_vec.cpu(),
        'ddpm_loss': ddpm_loss.item(),
        'vae_loss': vae_loss_val.item(),
        'correlation': correlation
    }

def visualize_gradient_comparison(results):
    """Visualize the comparison between DDPM and VAE gradients"""
    
    ddpm_grad_vec = results['ddpm_grad_vec']
    vae_grad_vec = results['vae_grad_vec']
    
    plt.figure(figsize=(15, 10))
    
    # 1. Gradient distributions
    plt.subplot(2, 3, 1)
    plt.hist(ddpm_grad_vec.numpy(), bins=50, alpha=0.7, label='DDPM', color='blue')
    plt.hist(vae_grad_vec.numpy(), bins=50, alpha=0.7, label='VAE', color='red')
    plt.xlabel('Gradient Value')
    plt.ylabel('Frequency')
    plt.title('Gradient Distributions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 2. Scatter plot of gradients
    plt.subplot(2, 3, 2)
    plt.scatter(ddpm_grad_vec.numpy(), vae_grad_vec.numpy(), alpha=0.6, s=1)
    plt.xlabel('DDPM Gradients')
    plt.ylabel('VAE Gradients')
    plt.title(f'Gradient Correlation: {results["correlation"]:.3f}')
    plt.grid(True, alpha=0.3)
    
    # Add diagonal line
    min_val = min(ddpm_grad_vec.min(), vae_grad_vec.min())
    max_val = max(ddpm_grad_vec.max(), vae_grad_vec.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    
    # 3. Gradient norms over time (simulated)
    plt.subplot(2, 3, 3)
    # Simulate multiple samples
    num_samples = 100
    ddpm_norms = []
    vae_norms = []
    
    for i in range(num_samples):
        # Simulate different gradient norms
        ddpm_norms.append(torch.norm(ddpm_grad_vec * (1 + 0.1 * torch.randn_like(ddpm_grad_vec))).item())
        vae_norms.append(torch.norm(vae_grad_vec * (1 + 0.1 * torch.randn_like(vae_grad_vec))).item())
    
    plt.plot(ddpm_norms, label='DDPM', color='blue', alpha=0.7)
    plt.plot(vae_norms, label='VAE', color='red', alpha=0.7)
    plt.xlabel('Sample Index')
    plt.ylabel('Gradient Norm')
    plt.title('Gradient Norms (Simulated)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. Loss comparison
    plt.subplot(2, 3, 4)
    losses = [results['ddpm_loss'], results['vae_loss']]
    labels = ['DDPM', 'VAE']
    colors = ['blue', 'red']
    
    bars = plt.bar(labels, losses, color=colors, alpha=0.7)
    plt.ylabel('Loss Value')
    plt.title('Loss Comparison')
    
    # Add loss values on bars
    for bar, loss in zip(bars, losses):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(losses)*0.01,
                f'{loss:.4f}', ha='center', va='bottom', fontsize=10)
    
    # 5. Gradient magnitude comparison
    plt.subplot(2, 3, 5)
    ddpm_magnitudes = torch.abs(ddpm_grad_vec).numpy()
    vae_magnitudes = torch.abs(vae_grad_vec).numpy()
    
    plt.hist(ddpm_magnitudes, bins=50, alpha=0.7, label='DDPM', color='blue')
    plt.hist(vae_magnitudes, bins=50, alpha=0.7, label='VAE', color='red')
    plt.xlabel('Gradient Magnitude')
    plt.ylabel('Frequency')
    plt.title('Gradient Magnitude Distributions')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xscale('log')
    
    # 6. Summary statistics
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    stats_text = f"""
    Summary Statistics:
    
    DDPM Loss: {results['ddpm_loss']:.6f}
    VAE Loss: {results['vae_loss']:.6f}
    
    DDPM Gradient Norm: {torch.norm(ddpm_grad_vec).item():.6f}
    VAE Gradient Norm: {torch.norm(vae_grad_vec).item():.6f}
    
    DDPM Gradient Mean: {ddpm_grad_vec.mean().item():.6f}
    VAE Gradient Mean: {vae_grad_vec.mean().item():.6f}
    
    DDPM Gradient Std: {ddpm_grad_vec.std().item():.6f}
    VAE Gradient Std: {vae_grad_vec.std().item():.6f}
    
    Correlation: {results['correlation']:.6f}
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig('ddpm_vs_vae_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"\nVisualization saved as 'ddpm_vs_vae_comparison.png'")

def main():
    """Run the demo"""
    print("Starting DDPM vs VAE comparison demo...")
    
    # Run the comparison
    results = demo_ddpm_vs_vae_gradients()
    
    # Create visualizations
    print("\nCreating visualizations...")
    visualize_gradient_comparison(results)
    
    print("\n" + "="*80)
    print("DEMO COMPLETED!")
    print("="*80)
    print("\nKey Takeaways:")
    print("1. DDPM and VAE have fundamentally different forward passes")
    print("2. Loss functions are completely different")
    print("3. Gradient computation follows the same principle but with different objectives")
    print("4. The gradient computation functions can be adapted by changing the forward pass and loss")
    print("5. Fisher matrix analysis works the same way for both approaches")

if __name__ == "__main__":
    main()

