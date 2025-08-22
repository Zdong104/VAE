import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

class DownBlock2D(nn.Module):
    """Downsampling block for VAE encoder"""
    def __init__(self, in_channels: int, out_channels: int, norm_num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.norm1 = nn.GroupNorm(norm_num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(norm_num_groups, out_channels)
        self.activation = nn.SiLU()
        
    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.activation(x)
        return x

class UpBlock2D(nn.Module):
    """Upsampling block for VAE decoder"""
    def __init__(self, in_channels: int, out_channels: int, norm_num_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(norm_num_groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(norm_num_groups, out_channels)
        self.activation = nn.SiLU()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        
    def forward(self, x: Tensor) -> Tensor:
        x = self.upsample(x)
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.activation(x)
        return x

class VAE(nn.Module):
    """Variational Autoencoder with architecture similar to DDPM configuration"""
    
    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 128,
        block_out_channels: Tuple[int, ...] = (16, 16),
        down_block_types: Tuple[str, ...] = ("DownBlock2D", "DownBlock2D"),
        up_block_types: Tuple[str, ...] = ("UpBlock2D", "UpBlock2D"),
        norm_num_groups: int = 8,
        num_classes: int = 2,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.block_out_channels = block_out_channels
        self.norm_num_groups = norm_num_groups
        self.num_classes = num_classes
        
        # Class embedding
        self.class_embedding = nn.Embedding(num_classes, latent_dim)
        
        # Encoder
        self.encoder = nn.ModuleList()
        in_ch = in_channels
        
        for i, out_ch in enumerate(block_out_channels):
            if down_block_types[i] == "DownBlock2D":
                self.encoder.append(DownBlock2D(in_ch, out_ch, norm_num_groups))
            in_ch = out_ch
        
        # Calculate the size after downsampling
        self.encoded_size = 28 // (2 ** len(block_out_channels))
        self.encoded_channels = block_out_channels[-1]
        
        # Latent space projections
        self.fc_mu = nn.Linear(self.encoded_size * self.encoded_size * self.encoded_channels, latent_dim)
        self.fc_logvar = nn.Linear(self.encoded_size * self.encoded_size * self.encoded_channels, latent_dim)
        
        # Decoder
        self.decoder = nn.ModuleList()
        in_ch = latent_dim
        
        for i, out_ch in enumerate(reversed(block_out_channels)):
            if up_block_types[-(i+1)] == "UpBlock2D":
                self.decoder.append(UpBlock2D(in_ch, out_ch, norm_num_groups))
            in_ch = out_ch
        
        # Final output layer
        self.final_conv = nn.Conv2d(block_out_channels[0], in_channels, kernel_size=3, padding=1)
        
    def encode(self, x: Tensor, labels: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Encode input to latent space"""
        h = x
        
        for layer in self.encoder:
            h = layer(h)
        
        h = h.view(h.size(0), -1)  # Flatten
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar
    
    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z: Tensor, labels: Optional[Tensor] = None) -> Tensor:
        """Decode latent vector to output"""
        if labels is not None:
            # Add class conditioning
            class_emb = self.class_embedding(labels)
            z = z + class_emb
        
        # Reshape for decoder
        h = z.view(z.size(0), self.latent_dim, 1, 1)
        h = h.expand(-1, -1, self.encoded_size, self.encoded_size)
        
        for layer in self.decoder:
            h = layer(h)
        
        # Final output
        output = self.final_conv(h)
        return torch.sigmoid(output)  # For MNIST, output in [0, 1]
    
    def forward(self, x: Tensor, labels: Optional[Tensor] = None) -> Tuple[Tensor, Tensor, Tensor]:
        """Forward pass"""
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z, labels)
        return recon_x, mu, logvar

def vae_loss(recon_x: Tensor, x: Tensor, mu: Tensor, logvar: Tensor, beta: float = 1.0) -> Tensor:
    """VAE loss function (reconstruction + KL divergence)"""
    # Reconstruction loss (binary cross entropy for MNIST)
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss

def create_vae_model(
    latent_dim: int = 128,
    block_out_channels: Tuple[int, ...] = (16, 16),
    down_block_types: Tuple[str, ...] = ("DownBlock2D", "DownBlock2D"),
    up_block_types: Tuple[str, ...] = ("UpBlock2D", "UpBlock2D"),
    norm_num_groups: int = 8,
    num_classes: int = 2,
) -> VAE:
    """Create VAE model with specified configuration"""
    return VAE(
        in_channels=1,
        latent_dim=latent_dim,
        block_out_channels=block_out_channels,
        down_block_types=down_block_types,
        up_block_types=up_block_types,
        norm_num_groups=norm_num_groups,
        num_classes=num_classes,
    )

