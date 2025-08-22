# VAE Analysis on MNIST (Classes 0 and 1)

This project implements a Variational Autoencoder (VAE) analysis on MNIST dataset with only 2 classes (0 and 1), focusing on computing gradient-based quantities for Fisher matrix analysis.

## Project Overview

### Task Description
- **Task 0**: Train VAE on MNIST digits 0 and 1
- **Architecture**: VAE with configuration similar to DDPM:
  - `block_out_channels=(16, 16)`
  - `down_block_types=("DownBlock2D","DownBlock2D")`
  - `up_block_types=("UpBlock2D","UpBlock2D")`
  - `norm_num_groups=8`
- **Training**: Only train on class 0
- **Hyperparameters**: Learning rate 2e-4, batch size 128

### Objectives
After training, compute the following quantities:
1. **μ (mu)**: Mean gradient vector
2. **c**: Optimal rank-1 coefficient
3. **F_diag**: Diagonal Fisher information
4. **param_scores**: Per-sample gradient vectors
5. **Fisher**: Full Fisher information matrix

Then analyze three Fisher matrix approximations:
- Diagonal form
- Rank-1 approximation (μμ^T)
- Optimal rank-1 approximation (c × μμ^T)

## Project Structure

```
├── vae_model.py              # VAE model implementation
├── data_utils.py             # Data loading utilities
├── vae_gradient_utils.py     # Gradient computation functions
├── train_vae.py              # Training script
├── analyze_vae.py            # Analysis script
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Installation

conda create -n VAE python=3.12

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure you have CUDA available (recommended for faster computation):
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Usage

### Step 1: Train the VAE Model

```bash
python train_vae.py
```

This will:
- Load MNIST data with only classes 0 and 1
- Create VAE model with specified architecture
- Train the model on class 0 data
- Save checkpoints in `./checkpoints/`
- Generate training visualizations

**Expected Output:**
- Training progress with loss values
- Model checkpoints saved
- Training history plot (`training_history.png`)
- Sample reconstructions (`reconstructions.png`)

### Step 2: Analyze the Trained Model

```bash
python analyze_vae.py
```

This will:
- Load the trained VAE model
- Compute μ, c, F_diag, param_scores, and Fisher matrix
- Calculate Fisher approximation errors
- Generate comprehensive visualizations
- Save results in `./analysis_results/`

**Expected Output:**
- Computation progress for each quantity
- Summary statistics
- Analysis visualizations (`vae_analysis_summary.png`)
- Saved results in PyTorch and pickle formats

## Key Components

### VAE Model (`vae_model.py`)
- **DownBlock2D**: Downsampling blocks for encoder
- **UpBlock2D**: Upsampling blocks for decoder
- **VAE**: Main model with encoder-decoder architecture
- **Class conditioning**: Embedding layer for class labels
- **Loss function**: VAE loss (reconstruction + KL divergence)

### Data Loading (`data_utils.py`)
- Filters MNIST for classes 0 and 1 only
- Organizes data by class
- Provides visualization utilities
- Returns DataLoader dictionaries

### Gradient Computation (`vae_gradient_utils.py`)
- **compute_rank1_coeff_and_mean_vae()**: Computes μ, c, F_diag
- **compute_param_scores_vae()**: Computes per-sample gradients
- **empirical_fisher_dense()**: Computes Fisher matrix
- **compute_fisher_approximations()**: Computes approximation errors

## Configuration

### Model Configuration
```python
config = {
    'latent_dim': 128,
    'block_out_channels': (16, 16),
    'down_block_types': ("DownBlock2D", "DownBlock2D"),
    'up_block_types': ("UpBlock2D", "UpBlock2D"),
    'norm_num_groups': 8,
    'num_classes': 2,
    'learning_rate': 2e-4,
    'batch_size': 128,
    'num_epochs': 100,
    'beta': 1.0,  # VAE loss weight
}
```

### Analysis Configuration
```python
analysis_config = {
    'target_class': 0,  # Only analyze class 0
    'max_samples': 1000,  # Limit for computational efficiency
    'beta': 1.0,
    'checkpoint_path': './checkpoints/best_model.pth',
    'save_dir': './analysis_results'
}
```

## Output Files

### Training Outputs
- `./checkpoints/best_model.pth`: Best trained model
- `./checkpoints/final_model.pth`: Final model state
- `./training_history.png`: Training loss curves
- `./reconstructions.png`: Sample reconstructions

### Analysis Outputs
- `./analysis_results/vae_analysis_class_0.pth`: PyTorch format results
- `./analysis_results/vae_analysis_class_0.pkl`: Pickle format results
- `./analysis_results/visualizations/vae_analysis_summary.png`: Summary plots

## Key Quantities Computed

### 1. μ (Mean Gradient)
- **Shape**: (D,) where D = number of model parameters
- **Computation**: Two-pass streaming algorithm
- **Purpose**: Represents average gradient direction

### 2. c (Optimal Rank-1 Coefficient)
- **Type**: Scalar
- **Formula**: c* = E[(μ^T g)^2] / ||μ||^4
- **Purpose**: Optimal scaling for rank-1 Fisher approximation

### 3. F_diag (Diagonal Fisher)
- **Shape**: (D,)
- **Computation**: E[||g||^2] per parameter
- **Purpose**: Diagonal approximation of Fisher matrix

### 4. param_scores (Per-sample Gradients)
- **Shape**: (N, D) where N = number of samples
- **Computation**: Individual gradient vectors for each sample
- **Purpose**: Used to compute full Fisher matrix

### 5. Fisher Matrix
- **Shape**: (D, D)
- **Computation**: param_scores^T @ param_scores
- **Purpose**: Ground truth Fisher information matrix

## Fisher Approximations

The analysis computes three approximations of the Fisher matrix:

1. **Diagonal**: F_diag = diag(diag(Fisher))
2. **Rank-1 Score**: F_r1 = μμ^T
3. **Optimal Rank-1**: F_r1_optimal = c × μμ^T

For each approximation, we compute the Frobenius norm error:
```
err = ||Fisher - Approximation||_F
```

## Visualization Features

The analysis generates comprehensive visualizations:

1. **μ Distribution**: Histogram of mean gradient values
2. **F_diag Distribution**: Histogram of diagonal Fisher values
3. **Fisher Heatmap**: Visual representation of Fisher matrix
4. **Diagonal Comparison**: F_diag vs Fisher diagonal
5. **Approximation Errors**: Bar chart of error values
6. **c* Value**: Optimal rank-1 coefficient

## Performance Considerations

- **Memory**: Fisher matrix computation can be memory-intensive for large models
- **Computation**: Use `max_samples` parameter to limit computation time
- **GPU**: CUDA acceleration is highly recommended
- **Precision**: Uses float64 for gradient computations for numerical stability

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce `max_samples` in analysis
   - Use smaller batch size
   - Use CPU if necessary

2. **Checkpoint Not Found**:
   - Ensure training completed successfully
   - Check checkpoint path in analysis script

3. **Data Loading Issues**:
   - Ensure internet connection for MNIST download
   - Check data directory permissions

### Debugging

- Enable verbose output in training script
- Check model parameter count matches expectations
- Verify data loading with visualization functions

## Extensions

This framework can be extended for:

1. **Multiple Classes**: Modify data loading for more classes
2. **Different Architectures**: Adapt VAE model architecture
3. **Alternative Losses**: Implement different VAE loss functions
4. **Additional Analysis**: Add more Fisher matrix approximations
5. **Comparative Studies**: Compare with other models (DDPM, etc.)

## References

- Kingma, D. P., & Welling, M. (2013). Auto-encoding variational bayes.
- Fisher Information Matrix in Deep Learning
- Rank-1 Matrix Approximations
- MNIST Dataset Analysis

