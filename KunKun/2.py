import torch
import torch.nn.functional as F
from tqdm import tqdm
import math

@torch.no_grad()
def _maybe_to(x, device):
    return x.to(device) if x.device != device else x

def compute_param_scores(
    model,
    t_level: int,
    loaders_by_class,          # e.g., your cl_mnist_train_loaders dict
    device: torch.device = torch.device("cuda"),
    target_class: int = 0,     # match your `if class_id != 0: continue`
    max_samples: int | None = None,
):
    """
    Compute per-sample parameter scores (gradients) for a DDPM-style model.

    Args:
        model: object with attributes `unet` and `scheduler`. The UNet forward should be
               compatible with (noisy_x, t[, labels]) and may return either a tensor or
               an object with `.sample`.
        t_level (int): fixed diffusion timestep to use.
        loaders_by_class (dict[int, DataLoader]): mapping class_id -> DataLoader yielding (images, labels).
        device (torch.device): device for computation.
        target_class (int): which class_id to use from `loaders_by_class`.
        max_samples (int|None): stop after collecting this many samples (None = all).

    Returns:
        param_scores: Tensor of shape (N, D) where N is number of samples processed and
                      D is the number of trainable parameters in `model.unet`.
    """
    model.eval()
    model = model.to(device)

    # Convenience handles
    unet = model.unet
    scheduler = model.scheduler

    param_scores = []
    n_collected = 0

    # Get the loader for the desired class
    if target_class not in loaders_by_class:
        raise KeyError(f"class_id {target_class} not found in loaders_by_class")
    loader = loaders_by_class[target_class]

    # Ensure autograd is enabled (we need grads!)
    # torch.set_grad_enabled(True)

    for images, labels in tqdm(loader, desc=f"param_scores@t={t_level}"):
        images = _maybe_to(images, device)
        labels = _maybe_to(labels, device)

        # Loop per-sample to get per-sample grads (simple and faithful to your code)
        for img, label in zip(images, labels):
            img = img.unsqueeze(0)     # (1, C, H, W)
            label = label.unsqueeze(0) # (1,)

            # Fix timestep t
            # random t in [0, 1000)
            t = torch.randint(0, 1000, (1,), device=device, dtype=torch.long)
            # t = torch.full((1,), int(t_level), device=device, dtype=torch.long)

            # Add noise
            noise = torch.randn_like(img, device=device)
            noisy_x = scheduler.add_noise(img, noise, t)

            # Forward UNet (handle conditional/unconditional + output types)
            try:
                out = unet(noisy_x, t, label)
            except TypeError:
                out = unet(noisy_x, t)

            pred_noise = out.sample if hasattr(out, "sample") else out

            # Compute per-sample loss and backward for grads w.r.t. UNet params
            unet.zero_grad()
            loss = F.mse_loss(pred_noise, noise)
            loss.backward()

            # Flatten/concat gradients into one vector
            grads = []
            for p in unet.parameters():
                if p.requires_grad and p.grad is not None:
                    grads.append(p.grad.reshape(-1))
            if not grads:
                raise RuntimeError("No gradients found on UNet parameters.")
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
    param_scores: (B, D) on CUDA, dtype=torch.float32 (recommended)
    Returns Fisher: (D, D) on CUDA, float32
    """
    assert param_scores.is_cuda, "Move param_scores to CUDA"
    # Enable TF32 for big speedups on Ampere+ with minor precision loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    X = param_scores.contiguous()                            # (B, D)
    B = X.shape[0]
    # Pre-scale to reduce one kernel and improve numerical stability
    X = X * (1.0 / math.sqrt(B))
    F = X.T @ X                                              # (D, D)
    return F




F_diag = torch.diag(torch.diag(Fisher))
err_diag = torch.linalg.norm(Fisher - F_diag)
print("Fisher diagonal error:", err_diag.item())

# rank-1 as score
F_r1_score = mu.unsqueeze(1) @ mu.unsqueeze(0)  # (D, D)
err_r1_score = torch.linalg.norm(Fisher - F_r1_score)
print("Fisher rank-1 score error:", err_r1_score.item())

F_r1_optimal = mu.unsqueeze(1) @ mu.unsqueeze(0) * c  # (D, D)
err_r1_optimal = torch.linalg.norm(Fisher - F_r1_optimal)
print("Fisher rank-1 optimal error:", err_r1_optimal.item())