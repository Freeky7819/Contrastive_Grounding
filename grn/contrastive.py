"""
GRN Contrastive Implementation
==============================

Geometric Resonance Network (GRN) for hallucination detection in language models.

Two implementations:
1. GRNLMLayer: Original residual-based GRN (SVD + QR projection)
2. GRNContrastive: Contrastive direction-based GRN (mean difference projection)
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass
class GRNConfig:
    """Configuration for residual-based GRN."""
    hidden_dim: int
    n_concepts: int  # Number of concept directions (span budget)


class GRNLMLayer:
    """
    Original residual-based GRN layer for language models.
    
    Uses SVD to find knowledge subspace from calibration hidden states,
    then projects new hidden states onto this subspace to compute grounding score.
    
    Methods:
        fit_to_knowledge(H): Build knowledge subspace from calibration hiddens
        get_grounding_score(h): Compute grounding score [0, 1], higher = more grounded
    """

    def __init__(self, config: GRNConfig, device: Optional[torch.device] = None):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.Q: Optional[torch.Tensor] = None  # [hidden_dim, k] orthonormal basis
        self.var_captured: float = 0.0

    def fit_to_knowledge(self, H: torch.Tensor) -> float:
        """
        Fit GRN subspace on calibration hidden states.
        
        Args:
            H: [N, hidden_dim] tensor of calibration hiddens (factual)
        
        Returns:
            var_captured: Fraction of variance captured by selected concepts
        """
        if H.ndim != 2 or H.shape[1] != self.config.hidden_dim:
            raise ValueError(f"Expected H shape [N, {self.config.hidden_dim}], got {tuple(H.shape)}")

        H = H.to(self.device).float()
        H_centered = H - H.mean(dim=0, keepdim=True)

        # SVD to find principal directions
        U, S, Vt = torch.linalg.svd(H_centered, full_matrices=False)

        k = min(self.config.n_concepts, Vt.shape[0])
        if k < 1:
            raise ValueError("n_concepts must be >= 1")

        V_top = Vt[:k, :].T  # [hidden_dim, k]

        # QR for orthonormal basis
        Q, _ = torch.linalg.qr(V_top)
        self.Q = Q  # [hidden_dim, k]

        # Variance captured
        var_captured = (S[:k] ** 2).sum() / (S ** 2).sum()
        self.var_captured = float(var_captured.item())
        return self.var_captured

    @torch.no_grad()
    def get_grounding_score(self, h: torch.Tensor) -> float:
        """
        Compute grounding score for a single hidden state.
        
        Args:
            h: [hidden_dim] tensor
        
        Returns:
            grounding_score in [0, 1] (higher = more grounded)
        """
        if self.Q is None:
            raise RuntimeError("GRN not fitted. Call fit_to_knowledge() first.")

        h = h.to(self.device).float()
        norm_h = torch.linalg.norm(h) + 1e-8

        # Project onto GRN subspace
        h_proj = (h @ self.Q) @ self.Q.T
        resid = h - h_proj
        resid_norm = torch.linalg.norm(resid)

        score = 1.0 - (resid_norm / norm_h)
        return float(score.item())


class GRNContrastive:
    """
    Contrastive GRN: Direction-based approach for hallucination detection.
    
    Core idea:
        - direction = mean(factual_h) - mean(halluc_h)
        - score(h) = h @ direction   (higher = more factual)
    
    This approach directly optimizes for separation between factual and
    hallucinated hidden states, often outperforming residual-based GRN.
    """

    def __init__(self):
        self.direction: Optional[torch.Tensor] = None  # Truth direction: mean_truth - mean_halluc
        self.halluc_direction: Optional[torch.Tensor] = None  # Halluc direction: mean_halluc - mean_truth
        self.scale: float = 1.0

    def fit(self, factual_h: torch.Tensor, halluc_h: torch.Tensor) -> None:
        """
        Fit contrastive direction using factual vs hallucinated hidden states.
        
        Args:
            factual_h: [N_f, hidden_dim] factual hidden states
            halluc_h: [N_h, hidden_dim] hallucinated hidden states
        """
        if factual_h.ndim != 2 or halluc_h.ndim != 2:
            raise ValueError("Expected 2D tensors for factual_h and halluc_h")

        mean_fact = factual_h.mean(dim=0)
        mean_hall = halluc_h.mean(dim=0)

        direction = mean_fact - mean_hall
        direction = F.normalize(direction, dim=0)

        self.direction = direction  # Truth direction
        self.halluc_direction = -direction  # Halluc direction (inverted)
        self.scale = float((mean_fact - mean_hall).norm().item())

    @torch.no_grad()
    def get_score(self, h: torch.Tensor):
        """
        Contrastive projection score: h · direction
        
        Args:
            h: Hidden state(s) - can be [hidden_dim] or [batch, hidden_dim]
        
        Returns:
            - float if single vector (1D input) - for backward compatibility
            - torch.Tensor if batch (2D input) - shape [batch]
        """
        if self.direction is None:
            raise RuntimeError("GRNContrastive not fitted. Call fit() first.")

        h = h.to(self.direction.device).float()
        
        # Handle both single vector and batch
        if h.dim() == 1:
            # Single vector: [hidden_dim]
            score = h @ self.direction
            return float(score.item())  # Returns float for backward compatibility
        elif h.dim() == 2:
            # Batch: [batch, hidden_dim]
            score = h @ self.direction  # [batch]
            return score  # Returns 1D tensor
        else:
            raise ValueError(f"Expected 1D or 2D tensor, got {h.dim()}D")
