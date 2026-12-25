"""
Differential Privacy Module for SecureFed-NIDS
===============================================
Implements DP-SGD with gradient clipping and noise injection.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Dict, Any, Tuple, Callable
import math
import secrets
from scipy.special import gammaln, logsumexp

from config import DP_CONFIG


def poisson_sample_indices(n: int, q: float, use_csprng: bool = True) -> np.ndarray:
    """Draw a pure Poisson-subsampled batch of indices (each item selected independently with prob q).

    Note: May legitimately return an empty array (len == 0), which must be
    passed to ``per_sample_clip_and_noise`` as a zero-sample noise step rather
    than forcing a fallback sample.
    """
    if n <= 0 or q <= 0.0:
        return np.empty(0, dtype=np.int64)
    if q >= 1.0:
        return np.arange(n, dtype=np.int64)
    if use_csprng:
        rng = secrets.SystemRandom()
        return np.array([i for i in range(n) if rng.random() < q], dtype=np.int64)
    return np.flatnonzero(np.random.random(n) < q)


def _rdp_gaussian_int(q: float, sigma: float, alpha: int) -> float:
    """Exact Poisson-subsampled Gaussian RDP at integer order alpha >= 2 (Mironov et al., 2019)."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha) / (2.0 * sigma ** 2)

    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    log_alpha_fact = gammaln(alpha + 1)

    log_terms = []
    for k in range(alpha + 1):
        log_binom = log_alpha_fact - gammaln(k + 1) - gammaln(alpha - k + 1)
        log_prob = (alpha - k) * log_1mq + k * log_q
        quad = (k * (k - 1)) / (2.0 * sigma ** 2)
        log_terms.append(log_binom + log_prob + quad)

    return float(logsumexp(log_terms)) / float(alpha - 1)


def compute_subsampled_gaussian_rdp(q: float, sigma: float, alpha: float) -> float:
    """Compute exact subsampled-Gaussian RDP at order alpha > 1 (Mironov et al., 2019)."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return float(alpha) / (2.0 * sigma ** 2)
    if float(alpha).is_integer() and alpha >= 2:
        return _rdp_gaussian_int(q, sigma, int(alpha))
    # Convexity / monotonicity upper bound for fractional alpha > 1:
    low = max(2, int(math.floor(alpha)))
    high = max(low + 1, int(math.ceil(alpha)))
    if alpha < 2.0:
        return _rdp_gaussian_int(q, sigma, 2)
    t = alpha - low
    return (1.0 - t) * _rdp_gaussian_int(q, sigma, low) + t * _rdp_gaussian_int(q, sigma, high)


class DPSGD:
    """
    Differentially Private Stochastic Gradient Descent.

    Implements:
    - Gradient clipping
    - Gaussian noise injection
    - Privacy budget tracking
    """

    def __init__(self, model: nn.Module, config: Optional[Dict[str, Any]] = None):
        self.model = model
        self.config = config or DP_CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # DP parameters
        self.epsilon = self.config.get("epsilon", 1.0)
        self.delta = self.config.get("delta", 1e-5)
        self.clipping_norm = self.config.get("clipping_norm", 1.0)
        self.noise_multiplier = self.config.get("noise_multiplier", 1.1)

        # Privacy accounting
        self.privacy_spent = 0.0
        self.steps = 0
        self.sampling_rate = 1.0  # Will be set based on batch size
        self.use_csprng = bool(self.config.get("use_csprng", True))

        # Track gradient norms
        self.gradient_norms = []

    def _sample_gaussian(self, shape, std: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.use_csprng:
            gen = torch.Generator(device=device)
            gen.manual_seed(secrets.randbits(64))
            return torch.normal(mean=0.0, std=std, size=shape, generator=gen, device=device, dtype=dtype)
        return torch.normal(mean=0.0, std=std, size=shape, device=device, dtype=dtype)

    def clip_gradients(self) -> float:
        """
        Clip gradients per-layer and compute total gradient norm.

        Returns:
            Average gradient norm before clipping
        """
        total_norm = 0.0

        for param in self.model.parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2

        total_norm = math.sqrt(total_norm)
        self.gradient_norms.append(total_norm)

        # Clip gradients
        clip_coef = self.clipping_norm / (total_norm + 1e-6)
        if clip_coef < 1:
            for param in self.model.parameters():
                if param.grad is not None:
                    param.grad.data.mul_(clip_coef)

        return total_norm

    def add_noise(self, batch_size: int = 1) -> None:
        """
        Add Gaussian noise scaled for an averaged mini-batch gradient: N(0, (sigma * C / B)^2 I).
        """
        denom = float(max(1, int(batch_size)))
        std = (self.noise_multiplier * self.clipping_norm) / denom
        for param in self.model.parameters():
            if param.grad is not None:
                noise = torch.normal(
                    mean=0.0,
                    std=std,
                    size=param.grad.shape,
                    device=param.grad.device,
                    dtype=param.grad.dtype,
                )
                param.grad.data.add_(noise)

    def per_sample_clip_and_noise(
        self,
        criterion: nn.Module,
        bx: torch.Tensor,
        by: torch.Tensor,
        extra_loss_fn: Optional[Callable[[], torch.Tensor]] = None,
        expected_batch_size: Optional[float] = None,
    ) -> Tuple[float, int]:
        """True sample-level DP-SGD step: clip each sample's gradient to C, sum, add N(0,(sigma*C)^2 I), normalize by expected batch size B.

        If ``bx`` is empty (an empty Poisson lot), performs a zero-sample Gaussian
        noise step normalized by ``expected_batch_size`` so the Poisson sampling
        distribution remains exact.
        """
        params = [p for p in self.model.parameters() if p.requires_grad]
        batch_len = int(bx.size(0))
        denom = float(expected_batch_size) if (expected_batch_size is not None and expected_batch_size > 0) else float(max(1, batch_len))
        noise_std = self.noise_multiplier * self.clipping_norm

        if batch_len == 0:
            for p in params:
                noise = self._sample_gaussian(p.data.shape, noise_std, p.data.device, p.data.dtype)
                p.grad = noise / denom
            self.steps += 1
            return 0.0, 0

        sum_grads = [torch.zeros_like(p.data) for p in params]
        total_loss = 0.0
        correct = 0
        per_sample_criterion = nn.CrossEntropyLoss(reduction="none")

        outputs = self.model(bx)
        losses = per_sample_criterion(outputs, by)
        total_loss = float(losses.sum().item())
        correct = int((outputs.argmax(dim=1) == by).sum().item())

        for i in range(batch_len):
            retain = i < (batch_len - 1) or (extra_loss_fn is not None)
            grads_i = torch.autograd.grad(
                losses[i],
                params,
                retain_graph=retain,
                allow_unused=True,
            )
            sq_norm = 0.0
            for g in grads_i:
                if g is not None:
                    sq_norm += float(torch.sum(g.detach() ** 2).item())
            norm_i = math.sqrt(sq_norm)
            self.gradient_norms.append(norm_i)
            scale = min(1.0, self.clipping_norm / max(norm_i, 1e-12))
            for acc, g in zip(sum_grads, grads_i):
                if g is not None:
                    acc.add_(g.detach(), alpha=scale)

        if extra_loss_fn is not None:
            extra_loss = extra_loss_fn()
            if torch.is_tensor(extra_loss) and extra_loss.requires_grad:
                extra_grads = torch.autograd.grad(extra_loss, params, allow_unused=True)
                for acc, g in zip(sum_grads, extra_grads):
                    if g is not None:
                        acc.add_(g.detach(), alpha=denom)

        for p, acc in zip(params, sum_grads):
            noise = self._sample_gaussian(acc.shape, noise_std, acc.device, acc.dtype)
            p.grad = (acc + noise) / denom

        self.steps += 1
        return total_loss / float(batch_len), correct

    def compute_privacy_spent(self, sampling_rate: float, steps: int, rounds: int = 1) -> float:
        """
        Compute exact (epsilon, delta)-DP budget using Mironov et al. (2019)
        Poisson-subsampled Gaussian RDP accounting, composed across all steps and FL rounds.
        """
        q = float(sampling_rate)
        T = int(steps) * max(1, int(rounds))
        sigma = float(self.noise_multiplier)

        if q <= 0 or sigma <= 0 or T <= 0:
            return float("inf") if (q <= 0 or sigma <= 0) else 0.0

        orders = [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128]
        log_inv_delta = math.log(1.0 / max(self.delta, 1e-12))
        best_eps = float("inf")

        for alpha in orders:
            rdp_step = compute_subsampled_gaussian_rdp(q, sigma, float(alpha))
            total_rdp = T * rdp_step
            eps = total_rdp + log_inv_delta / float(alpha - 1)
            if eps < best_eps:
                best_eps = eps

        self.privacy_spent = min(best_eps, 1000.0)
        return self.privacy_spent

    def get_privacy_budget(self) -> Dict[str, float]:
        """Get current privacy budget status."""
        return {
            "epsilon": self.epsilon,
            "delta": self.delta,
            "epsilon_spent": self.privacy_spent,
            "epsilon_remaining": max(0, self.epsilon - self.privacy_spent),
            "noise_multiplier": self.noise_multiplier,
            "clipping_norm": self.clipping_norm,
            "steps": self.steps
        }

    def is_budget_exceeded(self) -> bool:
        """Check if privacy budget has been exceeded."""
        return self.privacy_spent >= self.epsilon


class DPTrainer:
    """Trainer with differential privacy."""

    def __init__(self, model: nn.Module, config: Optional[Dict[str, Any]] = None):
        self.model = model
        self.config = config or DP_CONFIG
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # DP-SGD instance
        self.dp_sgd = DPSGD(model, config)

        # Optimizer (DP requires specific optimizer settings)
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.config.get("learning_rate", 0.01),
            momentum=0.9
        )

        self.criterion = nn.CrossEntropyLoss()

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "privacy_spent": [],
            "gradient_norms": []
        }

    def train_epoch(self, X_train: np.ndarray, y_train: np.ndarray,
                    batch_size: int = 256) -> Tuple[float, float]:
        """
        Train for one epoch with DP-SGD.

        Args:
            X_train, y_train: Training data
            batch_size: Batch size

        Returns:
            Tuple of (average_loss, accuracy)
        """
        if len(X_train) == 0:
            raise ValueError("Training set X_train cannot be empty.")
        batch_size = max(1, int(batch_size))

        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        # Create batches
        indices = np.random.permutation(len(X_train))
        sampling_rate = min(1.0, batch_size / len(X_train))

        for i in range(0, len(X_train), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch_x = torch.FloatTensor(X_train[batch_indices]).to(self.device)
            batch_y = torch.LongTensor(y_train[batch_indices]).to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)

            # Backward pass
            loss.backward()

            # DP steps: clip gradients
            grad_norm = self.dp_sgd.clip_gradients()

            # DP steps: add noise
            self.dp_sgd.add_noise()

            # Update weights
            self.optimizer.step()

            # Track metrics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += batch_y.size(0)
            correct += predicted.eq(batch_y).sum().item()

            # Update privacy accounting
            self.dp_sgd.steps += 1
            num_batches += 1

        # Compute privacy spent
        self.dp_sgd.privacy_spent = self.dp_sgd.compute_privacy_spent(
            sampling_rate=sampling_rate,
            steps=self.dp_sgd.steps
        )

        avg_loss = total_loss / max(1, num_batches)
        accuracy = correct / max(total, 1)

        return avg_loss, accuracy

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray, y_val: np.ndarray,
            epochs: int = 50, batch_size: int = 256) -> Dict[str, Any]:
        """
        Complete training loop with DP.

        Returns:
            Training history dictionary
        """
        print("\n" + "="*70)
        print(f"Training with Differential Privacy")
        print(f"Privacy Budget: ε={self.dp_sgd.epsilon}, δ={self.dp_sgd.delta}")
        print(f"Noise Multiplier: {self.dp_sgd.noise_multiplier}")
        print(f"Clipping Norm: {self.dp_sgd.clipping_norm}")
        print("="*70)

        val_acc = self.evaluate(X_val, y_val) if len(X_val) > 0 and epochs <= 0 else 0.0

        for epoch in range(epochs):
            # Train
            train_loss, train_acc = self.train_epoch(X_train, y_train, batch_size)

            # Validate
            val_acc = self.evaluate(X_val, y_val)

            # Update history
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["privacy_spent"].append(self.dp_sgd.privacy_spent)
            self.history["gradient_norms"].append(
                np.mean(self.dp_sgd.gradient_norms[-100:]) if self.dp_sgd.gradient_norms else 0
            )

            # Print progress
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{epochs} | "
                      f"Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Acc: {val_acc:.4f} | "
                      f"ε spent: {self.dp_sgd.privacy_spent:.4f}")

            # Check privacy budget
            if self.dp_sgd.is_budget_exceeded():
                print(f"\nPrivacy budget exceeded at epoch {epoch+1}!")
                break

        print("\n" + "="*70)
        print(f"DP Training Complete!")
        print(f"Final ε spent: {self.dp_sgd.privacy_spent:.4f}")
        print(f"Final Val Accuracy: {val_acc:.4f}")
        print("="*70)

        return self.history

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> float:
        """Evaluate model accuracy."""
        self.model.eval()

        with torch.no_grad():
            X_tensor = torch.FloatTensor(X).to(self.device)
            y_tensor = torch.LongTensor(y).to(self.device)

            outputs = self.model(X_tensor)
            _, predicted = outputs.max(1)
            accuracy = predicted.eq(y_tensor).sum().item() / len(y)

        return accuracy


def compare_dp_vs_non_dp(model: nn.Module,
                          X_train: np.ndarray, y_train: np.ndarray,
                          X_val: np.ndarray, y_val: np.ndarray,
                          privacy_levels: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Compare model performance with and without differential privacy.

    Args:
        model: Model architecture
        X_train, y_train: Training data
        X_val, y_val: Validation data
        privacy_levels: Dict of privacy level configurations

    Returns:
        Comparison results dictionary
    """
    privacy_levels = privacy_levels or DP_CONFIG.get("privacy_levels", {
        "none": {"epsilon": float('inf'), "noise_multiplier": 0},
        "low": {"epsilon": 2.0, "noise_multiplier": 0.5},
        "medium": {"epsilon": 1.0, "noise_multiplier": 1.0},
        "high": {"epsilon": 0.5, "noise_multiplier": 2.0}
    })

    results = {}

    for level_name, level_config in privacy_levels.items():
        print(f"\n{'='*60}")
        print(f"Training with Privacy Level: {level_name.upper()}")
        print(f"{'='*60}")

        if level_name == "none":
            # Train without DP
            from models.training import Trainer
            trainer = Trainer(model, config={"epochs": 10})
            history = trainer.fit(X_train, y_train, X_val, y_val,
                                 experiment_name=f"DP_Comparison_{level_name}")
            results[level_name] = {
                "accuracy": history["val_acc"][-1],
                "privacy_spent": 0.0
            }
        else:
            # Train with DP
            dp_config = {**DP_CONFIG, **level_config}
            trainer = DPTrainer(model, dp_config)
            history = trainer.fit(X_train, y_train, X_val, y_val, epochs=10)
            results[level_name] = {
                "accuracy": trainer.evaluate(X_val, y_val),
                "privacy_spent": trainer.dp_sgd.privacy_spent
            }

    return results


if __name__ == "__main__":
    # Test DP-SGD
    from models.architectures import ModelFactory
    from sklearn.datasets import make_classification

    print("Generating test data...")
    X, y = make_classification(n_samples=1000, n_features=78, n_informative=50,
                               n_classes=2, random_state=42)

    X_train, X_val = X[:800], X[800:]
    y_train, y_val = y[:800], y[800:]

    model = ModelFactory.create_model("mlp", 78, 2)

    dp_config = {
        "epsilon": 1.0,
        "delta": 1e-5,
        "clipping_norm": 1.0,
        "noise_multiplier": 1.1
    }

    trainer = DPTrainer(model, dp_config)
    history = trainer.fit(X_train, y_train, X_val, y_val, epochs=5)

    print("\nDP-SGD test completed!")