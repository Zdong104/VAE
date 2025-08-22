import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import os
import json
from datetime import datetime

from vae_model import create_vae_model, vae_loss
from data_utils import get_mnist_binary_data, get_class_statistics, visualize_samples

def train_vae(
    model,
    train_loader,
    val_loader,
    device,
    num_epochs=100,
    learning_rate=2e-4,
    beta=1.0,
    save_dir="./checkpoints",
    save_interval=10
):
    """Train VAE model"""
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Training history
    train_losses = []
    val_losses = []
    
    best_val_loss = float('inf')
    
    print(f"Starting training for {num_epochs} epochs...")
    print(f"Learning rate: {learning_rate}")
    print(f"Beta (KL weight): {beta}")
    print(f"Device: {device}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            recon_x, mu, logvar = model(images, labels)
            
            # Compute loss
            loss = vae_loss(recon_x, images, mu, logvar, beta)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'Loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / train_batches
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_batches = 0
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                images = images.to(device)
                labels = labels.to(device)
                
                # Forward pass
                recon_x, mu, logvar = model(images, labels)
                
                # Compute loss
                loss = vae_loss(recon_x, images, mu, logvar, beta)
                
                val_loss += loss.item()
                val_batches += 1
        
        avg_val_loss = val_loss / val_batches
        val_losses.append(avg_val_loss)
        
        print(f"Epoch {epoch+1}/{num_epochs}: Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'best_val_loss': best_val_loss,
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f"Saved best model with validation loss: {best_val_loss:.4f}")
        
        # Save checkpoint periodically
        if (epoch + 1) % save_interval == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'train_losses': train_losses,
                'val_losses': val_losses,
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
    
    # Save final model
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': avg_train_loss,
        'val_loss': avg_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, os.path.join(save_dir, 'final_model.pth'))
    
    return model, train_losses, val_losses

def plot_training_history(train_losses, val_losses, save_path="./training_history.png"):
    """Plot training history"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='blue')
    plt.plot(val_losses, label='Validation Loss', color='red')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('VAE Training History')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def visualize_reconstructions(model, test_loader, device, num_samples=8, save_path="./reconstructions.png"):
    """Visualize VAE reconstructions"""
    model.eval()
    
    # Get a batch of test data
    images, labels = next(iter(test_loader))
    images = images[:num_samples].to(device)
    labels = labels[:num_samples].to(device)
    
    with torch.no_grad():
        recon_x, _, _ = model(images, labels)
    
    # Plot original vs reconstructed
    fig, axes = plt.subplots(2, num_samples, figsize=(2*num_samples, 4))
    
    for i in range(num_samples):
        # Original
        axes[0, i].imshow(images[i].cpu().squeeze(), cmap='gray')
        axes[0, i].set_title(f'Original (Class {labels[i].item()})')
        axes[0, i].axis('off')
        
        # Reconstructed
        axes[1, i].imshow(recon_x[i].cpu().squeeze(), cmap='gray')
        axes[1, i].set_title(f'Reconstructed')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

def main():
    # Configuration
    config = {
        'latent_dim': 75,  # Optimized for ~68k parameters
        'block_out_channels': (8, 8),  # Reduced from (16, 16)
        'down_block_types': ("DownBlock2D", "DownBlock2D"),
        'up_block_types': ("UpBlock2D", "UpBlock2D"),
        'norm_num_groups': 8,
        'num_classes': 2,
        'learning_rate': 2e-4,
        'batch_size': 128,
        'num_epochs': 100,
        'beta': 1.0,
        'target_classes': [0, 1],
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print("Configuration:")
    print(json.dumps(config, indent=2))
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
    
    # Print data statistics
    get_class_statistics(loaders_by_class)
    
    # Visualize samples
    print("Visualizing sample images...")
    visualize_samples(loaders_by_class)
    
    # Create model
    print("Creating VAE model...")
    model = create_vae_model(
        latent_dim=config['latent_dim'],
        block_out_channels=config['block_out_channels'],
        down_block_types=config['down_block_types'],
        up_block_types=config['up_block_types'],
        norm_num_groups=config['norm_num_groups'],
        num_classes=config['num_classes']
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Get train and validation loaders for class 0 (as specified in task)
    train_loader = loaders_by_class[0]['train']
    val_loader = loaders_by_class[0]['test']  # Using test set as validation
    
    # Train model
    print("\nStarting training...")
    trained_model, train_losses, val_losses = train_vae(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=config['num_epochs'],
        learning_rate=config['learning_rate'],
        beta=config['beta']
    )
    
    # Plot training history
    print("Plotting training history...")
    plot_training_history(train_losses, val_losses)
    
    # Visualize reconstructions
    print("Visualizing reconstructions...")
    visualize_reconstructions(trained_model, val_loader, device)
    
    print("Training completed!")
    print(f"Best validation loss: {min(val_losses):.4f}")

if __name__ == "__main__":
    main()

