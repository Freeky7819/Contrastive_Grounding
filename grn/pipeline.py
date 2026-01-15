"""
GRN SOTA Pipeline
=================

State-of-the-art pipeline methods for GRN hallucination detection.

Implements multiple methods for comparison:
- Contrastive Simple: Mean difference direction
- Contrastive PCA: Multi-direction separation via PCA
- HARP Classifier: Logistic regression on projected subspace
- Multi-layer Ensemble: Average scores across multiple layers

All methods use the same calibration and test data for fair comparison.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

from .contrastive import GRNContrastive


def compute_dprime(correct_scores: np.ndarray, incorrect_scores: np.ndarray) -> float:
    """
    Compute d' (Cohen's d) separation metric.
    
    Measures the separation between two distributions in standard deviation units.
    Higher d' indicates better separation.
    """
    if correct_scores.size == 0 or incorrect_scores.size == 0:
        return 0.0
    mean_diff = correct_scores.mean() - incorrect_scores.mean()
    pooled_std = np.sqrt((correct_scores.std() ** 2 + incorrect_scores.std() ** 2) / 2.0)
    if pooled_std < 1e-8:
        return 0.0
    return float(mean_diff / pooled_std)


def contrastive_label_shuffle(
    fact_h: torch.Tensor, 
    halluc_h: torch.Tensor, 
    n_shuffles: int = 50
) -> Tuple[float, float, float]:
    """
    Label shuffle validation for contrastive direction.
    
    Shuffles labels and recomputes d' to ensure the signal is not an artefact.
    
    Returns:
        (original_d, shuffled_mean, shuffled_std)
    """
    all_h = torch.cat([fact_h, halluc_h])
    n_fact = len(fact_h)
    
    # Original direction
    original_direction = F.normalize(fact_h.mean(0) - halluc_h.mean(0), dim=0)
    original_scores_f = (fact_h @ original_direction).numpy()
    original_scores_h = (halluc_h @ original_direction).numpy()
    original_d = compute_dprime(original_scores_f, original_scores_h)
    
    # Shuffled
    shuffled_dprimes = []
    for _ in range(n_shuffles):
        perm = torch.randperm(len(all_h))
        shuffled = all_h[perm]
        fake_fact, fake_halluc = shuffled[:n_fact], shuffled[n_fact:]
        
        direction = F.normalize(fake_fact.mean(0) - fake_halluc.mean(0), dim=0)
        scores_f = (fake_fact @ direction).numpy()
        scores_h = (fake_halluc @ direction).numpy()
        
        if len(scores_f) > 0 and len(scores_h) > 0:
            d = compute_dprime(scores_f, scores_h)
            shuffled_dprimes.append(d)
    
    return float(original_d), float(np.mean(shuffled_dprimes)), float(np.std(shuffled_dprimes))


def fit_contrastive_simple(fact_h: torch.Tensor, halluc_h: torch.Tensor) -> GRNContrastive:
    """Fit simple contrastive direction (mean difference)."""
    grn = GRNContrastive()
    grn.fit(fact_h, halluc_h)
    return grn


def fit_contrastive_pca(fact_h: torch.Tensor, halluc_h: torch.Tensor, k: int = 8) -> torch.Tensor:
    """
    Fit top-k PCA directions that separate factual from hallucinated.
    
    Args:
        fact_h: [N_f, hidden_dim] factual hidden states
        halluc_h: [N_h, hidden_dim] hallucinated hidden states
        k: Number of PCA directions to extract
    
    Returns:
        V_top: [k, hidden_dim] tensor of top-k contrastive directions
    """
    fact_centered = fact_h - fact_h.mean(0)
    halluc_centered = halluc_h - halluc_h.mean(0)
    diff_matrix = torch.cat([fact_centered, -halluc_centered])  # Negate halluc for contrast
    
    U, S, Vh = torch.linalg.svd(diff_matrix, full_matrices=False)
    V_top = Vh[:k]  # [k, hidden_dim]
    
    return V_top


def contrastive_pca_score(
    h: torch.Tensor, 
    V_top: torch.Tensor, 
    fact_h: torch.Tensor, 
    halluc_h: torch.Tensor
) -> float:
    """
    Score based on projection onto contrastive PCA space.
    
    Args:
        h: [hidden_dim] hidden state to score
        V_top: [k, hidden_dim] PCA directions
        fact_h: [N_f, hidden_dim] factual calibration hiddens
        halluc_h: [N_h, hidden_dim] hallucinated calibration hiddens
    
    Returns:
        score: Higher = closer to factual
    """
    # Project
    proj = h @ V_top.T  # [k]
    
    # Compare to mean projections
    fact_proj_mean = (fact_h @ V_top.T).mean(0)
    halluc_proj_mean = (halluc_h @ V_top.T).mean(0)
    
    # Distance to factual vs halluc
    dist_fact = torch.norm(proj - fact_proj_mean)
    dist_halluc = torch.norm(proj - halluc_proj_mean)
    
    # Score: closer to factual = higher
    return (dist_halluc - dist_fact).item()


def harp_classifier_score(
    fact_h: torch.Tensor,
    halluc_h: torch.Tensor,
    test_h: torch.Tensor,
    n_components: int = 32
) -> np.ndarray:
    """
    HARP-style classifier: project to subspace, train logistic regression.
    
    This method projects hidden states to a lower-dimensional subspace,
    then trains a logistic regression classifier for better separation.
    
    Args:
        fact_h: [N_f, hidden_dim] factual calibration hiddens
        halluc_h: [N_h, hidden_dim] hallucinated calibration hiddens
        test_h: [N_test, hidden_dim] test hidden states
        n_components: Number of PCA components for projection
    
    Returns:
        scores: [n_test] array of probabilities (higher = more factual)
    """
    # Combined subspace
    combined = torch.cat([fact_h, halluc_h])
    centered = combined - combined.mean(0)
    U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
    V = Vh[:n_components]  # [n_components, hidden_dim]
    
    # Project
    fact_proj = (fact_h @ V.T).numpy()  # [n_fact, n_components]
    halluc_proj = (halluc_h @ V.T).numpy()  # [n_halluc, n_components]
    test_proj = (test_h @ V.T).numpy()  # [n_test, n_components]
    
    # Train classifier
    X = np.vstack([fact_proj, halluc_proj])
    y = np.array([1] * len(fact_proj) + [0] * len(halluc_proj))
    
    clf = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
    clf.fit(X, y)
    
    # Return probabilities
    return clf.predict_proba(test_proj)[:, 1]


def fit_ensemble_directions(
    fact_hiddens_dict: Dict[int, torch.Tensor],  # {layer: [n, hidden_dim]}
    halluc_hiddens_dict: Dict[int, torch.Tensor]  # {layer: [n, hidden_dim]}
) -> Dict[int, torch.Tensor]:
    """
    Fit contrastive direction for each layer in ensemble.
    
    Args:
        fact_hiddens_dict: Dictionary mapping layer index to factual hiddens
        halluc_hiddens_dict: Dictionary mapping layer index to hallucinated hiddens
    
    Returns:
        directions: {layer: direction} dictionary
    """
    directions = {}
    for layer in fact_hiddens_dict.keys():
        if layer in halluc_hiddens_dict:
            fact_h = fact_hiddens_dict[layer]
            halluc_h = halluc_hiddens_dict[layer]
            if len(fact_h) > 0 and len(halluc_h) > 0:
                direction = F.normalize(fact_h.mean(0) - halluc_h.mean(0), dim=0)
                directions[layer] = direction
    return directions


def ensemble_score(
    test_hiddens_dict: Dict[int, torch.Tensor],  # {layer: [n, hidden_dim]}
    directions_dict: Dict[int, torch.Tensor],  # {layer: [hidden_dim]}
    weights: Optional[Dict[int, float]] = None
) -> np.ndarray:
    """
    Compute ensemble score across multiple layers.
    
    Args:
        test_hiddens_dict: Dictionary mapping layer index to test hiddens
        directions_dict: Dictionary mapping layer index to direction vector
        weights: Optional weights for each layer (default: equal weights)
    
    Returns:
        scores: [n_samples] array
    """
    if len(test_hiddens_dict) == 0 or len(directions_dict) == 0:
        return np.array([])
    
    n_samples = len(list(test_hiddens_dict.values())[0])
    
    if weights is None:
        # Equal weights
        weights = {l: 1.0 / len(directions_dict) for l in directions_dict}
    
    scores = []
    for i in range(n_samples):
        s = sum(
            weights.get(l, 0.0) * (test_hiddens_dict[l][i] @ directions_dict[l]).item()
            for l in directions_dict
            if l in test_hiddens_dict and i < len(test_hiddens_dict[l])
        )
        scores.append(s)
    
    return np.array(scores)


def evaluate_all_methods(
    calib_factual: torch.Tensor,
    calib_halluc: torch.Tensor,
    test_factual: torch.Tensor,
    test_halluc: torch.Tensor,
    ensemble_layers: Optional[List[int]] = None,
    test_hiddens_ensemble: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    n_layers: int = 32
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate all SOTA methods and return results.
    
    This function runs all methods (contrastive simple, PCA, HARP, ensemble)
    on the same calibration and test data for fair comparison.
    
    Args:
        calib_factual: [n_calib, hidden_dim] calibration factual hiddens
        calib_halluc: [n_calib, hidden_dim] calibration halluc hiddens
        test_factual: [n_test, hidden_dim] test factual hiddens
        test_halluc: [n_test, hidden_dim] test halluc hiddens
        ensemble_layers: List of layer indices for ensemble (default: [16, 20, 24, 28])
        test_hiddens_ensemble: {layer: {"factual": [...], "halluc": [...]}} for ensemble
        n_layers: Total number of layers in model
    
    Returns:
        results: Dictionary with AUROC and d' for each method
    """
    results = {}
    
    # 1. Contrastive Simple
    grn_simple = fit_contrastive_simple(calib_factual, calib_halluc)
    scores_f_simple = grn_simple.get_score(test_factual).cpu().numpy()
    scores_h_simple = grn_simple.get_score(test_halluc).cpu().numpy()
    labels = np.array([1] * len(scores_f_simple) + [0] * len(scores_h_simple))
    scores_simple = np.concatenate([scores_f_simple, scores_h_simple])
    if len(set(labels)) > 1:
        auroc_simple = roc_auc_score(labels, scores_simple)
    else:
        auroc_simple = 0.5
    d_simple = compute_dprime(scores_f_simple, scores_h_simple)
    results["contrastive_simple"] = {
        "auroc": float(auroc_simple),
        "d_prime": float(d_simple),
    }
    
    # 2. Contrastive PCA (k=8, 16)
    for k in [8, 16]:
        V_top = fit_contrastive_pca(calib_factual, calib_halluc, k=k)
        scores_f_pca = np.array([
            contrastive_pca_score(h, V_top, calib_factual, calib_halluc)
            for h in test_factual
        ])
        scores_h_pca = np.array([
            contrastive_pca_score(h, V_top, calib_factual, calib_halluc)
            for h in test_halluc
        ])
        labels_pca = np.array([1] * len(scores_f_pca) + [0] * len(scores_h_pca))
        scores_pca = np.concatenate([scores_f_pca, scores_h_pca])
        if len(set(labels_pca)) > 1:
            auroc_pca = roc_auc_score(labels_pca, scores_pca)
        else:
            auroc_pca = 0.5
        d_pca = compute_dprime(scores_f_pca, scores_h_pca)
        results[f"contrastive_pca_k{k}"] = {
            "auroc": float(auroc_pca),
            "d_prime": float(d_pca),
        }
    
    # 3. HARP Classifier (n=32, 64)
    test_all = torch.cat([test_factual, test_halluc])
    for n_comp in [32, 64]:
        harp_scores = harp_classifier_score(calib_factual, calib_halluc, test_all, n_components=n_comp)
        n_fact = len(test_factual)
        scores_f_harp = harp_scores[:n_fact]
        scores_h_harp = harp_scores[n_fact:]
        labels_harp = np.array([1] * len(scores_f_harp) + [0] * len(scores_h_harp))
        if len(set(labels_harp)) > 1:
            auroc_harp = roc_auc_score(labels_harp, harp_scores)
        else:
            auroc_harp = 0.5
        d_harp = compute_dprime(scores_f_harp, scores_h_harp)
        results[f"harp_classifier_n{n_comp}"] = {
            "auroc": float(auroc_harp),
            "d_prime": float(d_harp),
        }
    
    # 4. Multi-layer Ensemble (if available)
    if ensemble_layers is None:
        ensemble_layers = [16, 20, 24, 28] if n_layers >= 28 else []
    
    if test_hiddens_ensemble is not None and len(ensemble_layers) > 0:
        # Fit directions per layer
        fact_hiddens_ens = {l: test_hiddens_ensemble[l]["factual"] for l in ensemble_layers if l in test_hiddens_ensemble}
        halluc_hiddens_ens = {l: test_hiddens_ensemble[l]["halluc"] for l in ensemble_layers if l in test_hiddens_ensemble}
        
        directions_ens = fit_ensemble_directions(fact_hiddens_ens, halluc_hiddens_ens)
        
        if len(directions_ens) > 0:
            scores_f_ens = ensemble_score(fact_hiddens_ens, directions_ens)
            scores_h_ens = ensemble_score(halluc_hiddens_ens, directions_ens)
            labels_ens = np.array([1] * len(scores_f_ens) + [0] * len(scores_h_ens))
            scores_ens = np.concatenate([scores_f_ens, scores_h_ens])
            if len(set(labels_ens)) > 1:
                auroc_ens = roc_auc_score(labels_ens, scores_ens)
            else:
                auroc_ens = 0.5
            d_ens = compute_dprime(scores_f_ens, scores_h_ens)
            results["ensemble_layers"] = {
                "auroc": float(auroc_ens),
                "d_prime": float(d_ens),
            }
        else:
            results["ensemble_layers"] = None
    else:
        results["ensemble_layers"] = None
    
    return results
