import torch
import torch.nn.functional as F
from tqdm import tqdm
import math
from typing import Dict, Optional
from torch.utils.data import DataLoader

@torch.no_grad()
def _maybe_to(x, device):
    return x.to(device) if x.device != device else x

def compute_rank1_coeff_and_mean_vae(
    model,
    loaders_by_class,                 # dict[int, DataLoader] yielding (images, labels)
    device: torch.device = torch.device("cuda"),
    target_class: int = 0,
    max_samples: int | None = None,
    eps: float = 1e-12,
    dtype: torch.dtype = torch.float64,  # use float64 for stable inner products
    beta: float = 1.0,  # VAE loss weight
):
    """
    Streaming, two-pass computation for VAE of:
      - mu: E[g]  (flattened over all trainable VAE parameters)
      - c*: optimal rank-1 coefficient along mu mu^T:
            c* = E[(mu^T g)^2] / ||mu||^4
    No (B,D) allocation; only a running mean and scalar accumulators.

    Returns:
      c_star (scalar tensor on `device` with `dtype`)
      mu     (1-D tensor of length D on `device` with `dtype`)
      F_diag (1-D tensor of length D on `device` with `dtype`)
    """
    model.eval()
    model = model.to(device)

    if target_class not in loaders_by_class:
        raise KeyError(f"class_id {target_class} not found in loaders_by_class")
    loader = loaders_by_class[target_class]['train']  # Use training data

    torch.set_grad_enabled(True)

    # ---------------- PASS 1: compute mu = E[g] ----------------
    mu = None
    diag_sum = None
    N = 0

    pbar = tqdm(loader, desc=f"[pass1] mu for VAE class={target_class}")
    for images, labels in pbar:
        images = _maybe_to(images, device)
        labels = _maybe_to(labels, device)

        for img, label in zip(images, labels):
            img = img.unsqueeze(0)
            label = label.unsqueeze(0)

            # VAE forward pass
            recon_x, mu_latent, logvar_latent = model(img, label)
            
            # VAE loss
            loss = vae_loss(recon_x, img, mu_latent, logvar_latent, beta)

            model.zero_grad(set_to_none=True)
            loss.backward()

            # flatten current sample's gradient
            grads = [p.grad.reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not grads:
                raise RuntimeError("No gradients found on VAE parameters.")
            g = torch.cat(grads).to(dtype)

            if mu is None:
                mu = torch.zeros_like(g, device=device, dtype=dtype)
                diag_sum = torch.zeros_like(g, device=device, dtype=dtype)

            mu += g
            diag_sum += g * g  # accumulate ||g||^2 for each sample
            N += 1

            model.zero_grad(set_to_none=True)  # free grads ASAP

            if max_samples is not None and N >= max_samples:
                break
        if max_samples is not None and N >= max_samples:
            break

    if mu is None or N == 0:
        raise RuntimeError("Collected zero gradients. Check data/forward pass.")
    mu /= float(N)
    F_diag = diag_sum / float(N)  # E[||g||^2] per parameter
    mu_norm2 = (mu @ mu)

    if mu_norm2 <= eps:
        # Degenerate direction; best rank-1 coeff is 0
        return torch.zeros((), device=device, dtype=dtype), mu, F_diag

    # ---------------- PASS 2: compute a = E[(mu^T g)^2] ----------------
    sum_proj2 = torch.zeros((), device=device, dtype=dtype)
    M = 0

    pbar = tqdm(loader, desc=f"[pass2] c* for VAE class={target_class}")
    for images, labels in pbar:
        images = _maybe_to(images, device)
        labels = _maybe_to(labels, device)

        for img, label in zip(images, labels):
            img = img.unsqueeze(0)
            label = label.unsqueeze(0)

            # VAE forward pass
            recon_x, mu_latent, logvar_latent = model(img, label)
            
            # VAE loss
            loss = vae_loss(recon_x, img, mu_latent, logvar_latent, beta)

            model.zero_grad(set_to_none=True)
            loss.backward()

            grads = [p.grad.reshape(-1) for p in model.parameters() if p.requires_grad and p.grad is not None]
            g = torch.cat(grads).to(dtype)

            s = (g @ mu)            # scalar projection
            sum_proj2 += s * s      # accumulate (mu^T g)^2
            M += 1

            model.zero_grad(set_to_none=True)

            if max_samples is not None and M >= max_samples:
                break
        if max_samples is not None and M >= max_samples:
            break

    a = sum_proj2 / float(M)        # a = E[(mu^T g)^2]
    c_star = a / (mu_norm2 * mu_norm2 + eps)

    return c_star, mu, F_diag

def compute_param_scores_vae(
    model,
    loaders_by_class,          # e.g., your cl_mnist_train_loaders dict
    device: torch.device = torch.device("cuda"),
    target_class: int = 0,     # match your `if class_id != 0: continue`
    max_samples: int | None = None,
    beta: float = 1.0,  # VAE loss weight
):
    """
    Compute per-sample parameter scores (gradients) for a VAE model.

    Args:
        model: VAE model
        loaders_by_class (dict[int, DataLoader]): mapping class_id -> DataLoader yielding (images, labels).
        device (torch.device): device for computation.
        target_class (int): which class_id to use from `loaders_by_class`.
        max_samples (int|None): stop after collecting this many samples (None = all).
        beta (float): VAE loss weight

    Returns:
        param_scores: Tensor of shape (N, D) where N is number of samples processed and
                      D is the number of trainable parameters in the VAE model.
    """
    model.eval()
    model = model.to(device)

    param_scores = []
    n_collected = 0

    # Get the loader for the desired class
    if target_class not in loaders_by_class:
        raise KeyError(f"class_id {target_class} not found in loaders_by_class")
    loader = loaders_by_class[target_class]['train']

    for images, labels in tqdm(loader, desc=f"param_scores for VAE class={target_class}"):
        images = _maybe_to(images, device)
        labels = _maybe_to(labels, device)

        # Loop per-sample to get per-sample grads
        for img, label in zip(images, labels):
            img = img.unsqueeze(0)     # (1, C, H, W)
            label = label.unsqueeze(0) # (1,)

            # VAE forward pass
            recon_x, mu_latent, logvar_latent = model(img, label)
            
            # VAE loss
            loss = vae_loss(recon_x, img, mu_latent, logvar_latent, beta)

            # Compute per-sample loss and backward for grads w.r.t. VAE params
            model.zero_grad()
            loss.backward()

            # Flatten/concat gradients into one vector
            grads = []
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    grads.append(p.grad.reshape(-1))
            if not grads:
                raise RuntimeError("No gradients found on VAE parameters.")
            g_vec = torch.cat(grads).detach().cpu()  # (D,)
            param_scores.append(g_vec)

            n_collected += 1
            if max_samples is not None and n_collected >= max_samples:
                break

        if max_samples is not None and n_collected >= max_samples:
            break

    # Stack into (N, D)
    if len(param_scores) == 0:
        raise RuntimeError("Collected zero param_scores. Check your data and forward pass.")
    param_scores = torch.stack(param_scores, dim=0).to(device)
    return param_scores

@torch.no_grad()
def empirical_fisher_dense(param_scores: torch.Tensor) -> torch.Tensor:
    """
    param_scores: (B, D) on CUDA or CPU, dtype=torch.float32 (recommended)
    Returns Fisher: (D, D) on same device as param_scores, float32
    """
    # Enable TF32 for big speedups on Ampere+ with minor precision loss (only on CUDA)
    if param_scores.is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    X = param_scores.contiguous()                            # (B, D)
    B = X.shape[0]
    # Pre-scale to reduce one kernel and improve numerical stability
    X = X * (1.0 / math.sqrt(B))
    F = X.T @ X                                              # (D, D)
    return F

def vae_loss(recon_x: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """VAE loss function (reconstruction + KL divergence)"""
    # Reconstruction loss (binary cross entropy for MNIST)
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kl_loss

def compute_fisher_approximations(Fisher: torch.Tensor, mu: torch.Tensor, c: torch.Tensor):
    """
    Compute Fisher matrix approximations and their errors.
    
    Args:
        Fisher: Ground truth Fisher matrix (D, D)
        mu: Mean gradient vector (D,)
        c: Optimal rank-1 coefficient (scalar)
    
    Returns:
        Dictionary with approximation errors
    """
    D = Fisher.shape[0]
    
    # Diagonal approximation
    F_diag = torch.diag(torch.diag(Fisher))
    err_diag = torch.linalg.norm(Fisher - F_diag)
    
    # Rank-1 approximation (mu mu^T)
    F_r1_score = mu.unsqueeze(1) @ mu.unsqueeze(0)  # (D, D)
    err_r1_score = torch.linalg.norm(Fisher - F_r1_score)
    
    # Optimal rank-1 approximation (c * mu mu^T)
    F_r1_optimal = mu.unsqueeze(1) @ mu.unsqueeze(0) * c  # (D, D)
    err_r1_optimal = torch.linalg.norm(Fisher - F_r1_optimal)
    
    return {
        'F_diag': F_diag,
        'F_r1_score': F_r1_score,
        'F_r1_optimal': F_r1_optimal,
        'err_diag': err_diag.item(),
        'err_r1_score': err_r1_score.item(),
        'err_r1_optimal': err_r1_optimal.item()
    }

