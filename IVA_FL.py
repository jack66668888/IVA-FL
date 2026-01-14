import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from copy import deepcopy
from typing import List, Tuple, Optional

class IVA_FL_Client:
    """
    Core Implementation of the IVA-FL Algorithm (Client-Side).
    
    This class implements the three key mechanisms proposed in the paper:
    1. Information Value Scoring (IVS) - [Eq. 2]
    2. Adaptive Gradient Processing (Clipping & Smoothing) - [Eq. 3-6]
    3. Adaptive Noise Injection (ANI) - [Eq. 7-8]
    """

    def __init__(self, 
                 model: nn.Module, 
                 train_loader: torch.utils.data.DataLoader,
                 criterion: nn.Module,
                 optimizer: optim.Optimizer,
                 device: torch.device,
                 args):
        """
        Args:
            model: The local model (e.g., MLP).
            train_loader: DataLoader for local data.
            criterion: Loss function (e.g., CrossEntropyLoss).
            optimizer: Local optimizer (e.g., SGD/Adam).
            device: Computing device (CPU/GPU).
            args: Hyperparameters container containing:
                - tau (float): Temperature for IVS.
                - c_base (float): Base clipping norm.
                - lambda_val (float): Clipping modulation factor (lambda).
                - rho_base (float): Base smoothing radius.
                - gamma (float): Smoothing decay factor.
                - sigma_base (float): Base noise multiplier.
                - eta (float): Numerical stability constant.
        """
        self.model = model
        self.train_loader = train_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.args = args

    def compute_ivs(self, losses: torch.Tensor) -> torch.Tensor:
        """
        Mechanism I: Information Value Scoring (IVS).
        
        Implements Eq. (2):
        IVS_i = exp(L_i / tau) / sum(exp(L_j / tau))
        """
        # Numerical stability: subtract max before exp
        scaled_losses = losses / self.args.tau
        scaled_losses = scaled_losses - scaled_losses.max() 
        ivs = torch.softmax(scaled_losses, dim=0)
        return ivs

    def adaptive_clipping(self, gradient: torch.Tensor, ivs_i: float, batch_size: int) -> Tuple[torch.Tensor, float]:
        """
        Mechanism II (Part A): Adaptive Gradient Clipping.
        
        Implements Eq. (3) & (4):
        C_i = C_base * (1 + lambda * IVS_i * L)
        g_bar_i = g_i / max(1, ||g_i||_2 / C_i)
        """
        # Calculate Personalized Clipping Threshold C_i [Eq. 3]
        c_i = self.args.c_base * (1 + self.args.lambda_val * ivs_i * batch_size)
        
        # Calculate L2 norm of the gradient
        grad_norm = gradient.norm(2)
        
        # Perform Clipping [Eq. 4]
        clip_factor = max(1.0, float(grad_norm) / c_i)
        clipped_grad = gradient / clip_factor
        
        return clipped_grad, c_i

    def adaptive_smoothing_step(self, x_i: torch.Tensor, y_i: torch.Tensor, 
                              clipped_grad: torch.Tensor, ivs_i: float, batch_size: int) -> torch.Tensor:
        """
        Mechanism II (Part B): Adaptive Gradient Smoothing.
        
        Implements Eq. (5) & (6):
        1. Calculate perturbation radius rho_i [Eq. 5]
        2. Perturb weights: theta_hat = theta + rho_i * (g_bar / ||g_bar||)
        3. Compute smoothed gradient: g'_i = grad(Loss(theta_hat)) [Eq. 6]
        """
        # 1. Calculate perturbation radius rho_i [Eq. 5]
        rho_i = self.args.rho_base * np.exp(-self.args.gamma * ivs_i * batch_size)
        
        # Save original model parameters
        original_state = deepcopy(self.model.state_dict())
        
        # 2. Perturb model parameters to find flat region
        # We need to flatten the params and grad to perform the update easily, 
        # or iterate through parameters. Here we iterate for clarity.
        
        # Normalize the clipped gradient to get direction
        grad_norm = clipped_grad.norm(2)
        if grad_norm > 1e-9:
            perturb_direction = clipped_grad / grad_norm
        else:
            perturb_direction = torch.zeros_like(clipped_grad)

        # Apply perturbation: theta_hat = theta + rho * direction
        # Note: Since 'clipped_grad' is a single flattened vector in this simplified view,
        # in real implementation we apply this per parameter tensor.
        # Below is the logic mapped to PyTorch parameters:
        
        with torch.no_grad():
            grad_offset = 0
            for param in self.model.parameters():
                if param.grad is not None:
                    numel = param.numel()
                    # Extract corresponding chunk from flattened perturbation direction
                    g_chunk = perturb_direction[grad_offset : grad_offset + numel].view_as(param)
                    param.add_(g_chunk * rho_i)
                    grad_offset += numel
        
        # 3. Compute smoothed gradient g'_i at perturbed point [Eq. 6]
        self.optimizer.zero_grad()
        output = self.model(x_i.unsqueeze(0)) # Forward pass with perturbed weights
        loss = self.criterion(output, y_i.unsqueeze(0))
        
        # Calculate gradients for the perturbed model
        grads = torch.autograd.grad(loss, self.model.parameters())
        smoothed_grad = torch.cat([g.view(-1) for g in grads])
        
        # Restore original model parameters
        self.model.load_state_dict(original_state)
        
        return smoothed_grad

    def calculate_noise_variance(self, ivs_i: float, c_i: float, batch_size: int) -> float:
        """
        Mechanism III: Calculate Adaptive Noise Variance.
        
        Implements Eq. (7) and noise term in Eq. (8):
        sigma_i = sigma_base / (eta + IVS_i * L)
        Variance_i = (sigma_i * C_i)^2
        """
        # Calculate Personalized Noise Multiplier sigma_i [Eq. 7]
        sigma_i = self.args.sigma_base / (self.args.eta + ivs_i * batch_size)
        
        # Return variance contribution of this sample
        return (sigma_i * c_i) ** 2

    def train_step(self):
        """
        Executes one round of local training (one epoch or steps).
        Corresponds to the 'ClientUpdate' procedure in Algorithm 1.
        """
        self.model.train()
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            batch_size = len(data)
            
            # --- Step 1: Calculate Per-Sample Losses & IVS ---
            # To get individual losses for IVS, we set reduction='none'
            criterion_none = nn.CrossEntropyLoss(reduction='none')
            with torch.no_grad():
                outputs = self.model(data)
                losses = criterion_none(outputs, target)
            
            # Compute IVS vector for the batch [Eq. 2]
            ivs_batch = self.compute_ivs(losses)
            
            # --- Step 2 & 3: Process Each Sample Individually ---
            # Note: For strict DP, we need per-sample gradients. 
            # We iterate through the batch to demonstrate the logic clearly. 
            # (In production, Opacus/functorch can vectorize this)
            
            batch_smoothed_grads = []
            total_noise_variance = 0.0
            
            for i in range(batch_size):
                x_i = data[i]
                y_i = target[i]
                ivs_i = ivs_batch[i].item()
                
                # A. Get Raw Gradient g_i
                self.optimizer.zero_grad()
                out_i = self.model(x_i.unsqueeze(0))
                loss_i = self.criterion(out_i, y_i.unsqueeze(0))
                
                # Compute gradients manually
                raw_grads = torch.autograd.grad(loss_i, self.model.parameters())
                # Flatten gradients for easy vector operations
                g_i = torch.cat([g.view(-1) for g in raw_grads])
                
                # B. Adaptive Clipping [Eq. 3-4]
                g_bar_i, c_i = self.adaptive_clipping(g_i, ivs_i, batch_size)
                
                # C. Adaptive Smoothing [Eq. 5-6]
                # Note: This step requires a 2nd forward/backward pass
                g_prime_i = self.adaptive_smoothing_step(x_i, y_i, g_bar_i, ivs_i, batch_size)
                
                # Accumulate gradients
                batch_smoothed_grads.append(g_prime_i)
                
                # D. Accumulate Noise Variance [Eq. 7-8 part]
                # Variance is additive for independent Gaussian noise
                total_noise_variance += self.calculate_noise_variance(ivs_i, c_i, batch_size)
            
            # --- Step 4: Aggregation and Noise Injection [Eq. 8] ---
            
            # Sum up processed gradients
            summed_grad = torch.stack(batch_smoothed_grads).sum(dim=0)
            
            # Generate Aggregate Noise
            # Noise ~ N(0, sum((sigma_i * C_i)^2) * I)
            std_dev = np.sqrt(total_noise_variance)
            noise = torch.normal(mean=0.0, std=std_dev, size=summed_grad.shape, device=self.device)
            
            # Final noisy update (Average)
            final_grad = (summed_grad + noise) / batch_size
            
            # --- Step 5: Update Local Model ---
            # Assign the computed noisy gradients to the model parameters
            grad_offset = 0
            for param in self.model.parameters():
                numel = param.numel()
                if param.requires_grad:
                    # Extract chunk and reshape
                    param.grad = final_grad[grad_offset : grad_offset + numel].view_as(param)
                    grad_offset += numel
            
            # Optimizer step
            self.optimizer.step()
            self.optimizer.zero_grad()
            
        return self.model.state_dict()

# Example usage (commented out for library usage)
"""
if __name__ == "__main__":
    # Mock arguments
    class Args:
        tau = 1.0
        c_base = 1.0
        lambda_val = 0.5
        rho_base = 0.05
        gamma = 1.0
        sigma_base = 0.5
        eta = 1e-6
    
    # Initialize Client
    # client = IVA_FL_Client(model, loader, criterion, optimizer, device, Args())
    # client.train_step()
"""