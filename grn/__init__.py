"""
GRN (Geometric Resonance Network) Hallucination Detector

A geometric approach to detecting hallucinations in language models by analyzing
hidden state representations in a learned knowledge subspace.
"""

from .contrastive import GRNContrastive, GRNLMLayer, GRNConfig
from .pipeline import (
    compute_dprime,
    fit_contrastive_simple,
    fit_contrastive_pca,
    contrastive_pca_score,
    harp_classifier_score,
    fit_ensemble_directions,
    ensemble_score,
    evaluate_all_methods,
    contrastive_label_shuffle,
)
from .validation import GRNValidator, GRNValidatorConfig

__version__ = "1.0.0"
__all__ = [
    "GRNContrastive",
    "GRNLMLayer",
    "GRNConfig",
    "GRNValidator",
    "GRNValidatorConfig",
    "compute_dprime",
    "fit_contrastive_simple",
    "fit_contrastive_pca",
    "contrastive_pca_score",
    "harp_classifier_score",
    "fit_ensemble_directions",
    "ensemble_score",
    "evaluate_all_methods",
    "contrastive_label_shuffle",
]
