"""
GRN Validation Tests
====================

Validation suite to confirm that GRN signal is not an artefact.

Implements the following tests on real hidden states:

1. Label shuffle:
   - Shuffle labels between factual and hallucination hidden states.
   - Expected: d' -> ~0, AUROC -> ~0.5

2. Random V:
   - Replace GRN subspace with random orthonormal basis.
   - Expected: d' -> ~0, AUROC -> ~0.5

3. Inverted calibration:
   - Calibrate GRN on hallucination hiddens instead of factual.
   - Expected: d' < 0 (scores higher for hallucinations)

4. Cross-validation:
   - Multiple random calibration splits; measure std of d' across splits.
   - Expected: CV std < 0.3
"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from .contrastive import GRNConfig, GRNLMLayer


def compute_dprime(factual_scores, myth_scores) -> float:
    """Compute d' (Cohen's d) separation metric."""
    factual_scores = np.asarray(factual_scores, dtype=np.float32)
    myth_scores = np.asarray(myth_scores, dtype=np.float32)
    if len(factual_scores) == 0 or len(myth_scores) == 0:
        return 0.0
    mean_diff = factual_scores.mean() - myth_scores.mean()
    pooled_std = np.sqrt((factual_scores.std() ** 2 + myth_scores.std() ** 2) / 2.0)
    if pooled_std < 1e-8:
        return 0.0
    return float(mean_diff / pooled_std)


@dataclass
class GRNValidatorConfig:
    """Configuration for GRN validation tests."""
    hidden_dim: int
    n_concepts: int
    n_splits: int = 5


class GRNValidator:
    """
    Run validation tests on GRN using real hidden states.
    
    Inputs:
        fact_hiddens: [N_f, hidden_dim] factual (correct) hidden states
        myth_hiddens: [N_m, hidden_dim] hallucination (incorrect) hidden states
    """

    def __init__(self, config: GRNValidatorConfig):
        self.config = config

    def _fit_grn(self, calib_hiddens: torch.Tensor) -> GRNLMLayer:
        """Fit GRN on calibration hidden states."""
        grn_cfg = GRNConfig(hidden_dim=self.config.hidden_dim, n_concepts=self.config.n_concepts)
        grn = GRNLMLayer(grn_cfg)
        grn.fit_to_knowledge(calib_hiddens)
        return grn

    def _scores_from_grn(
        self, grn: GRNLMLayer, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor
    ) -> Tuple[list, list]:
        """Compute scores for factual and myth hidden states."""
        factual_scores = [grn.get_grounding_score(h) for h in fact_hiddens]
        myth_scores = [grn.get_grounding_score(h) for h in myth_hiddens]
        return factual_scores, myth_scores

    def test_label_shuffle(self, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor) -> Dict:
        """
        Shuffle labels and recompute d'. Expect near 0.
        """
        all_hiddens = torch.cat([fact_hiddens, myth_hiddens], dim=0)
        n_total = all_hiddens.shape[0]
        idx = torch.randperm(n_total)
        shuffled = all_hiddens[idx]

        # Randomly split into two groups of same sizes as original
        n_f = fact_hiddens.shape[0]
        shuffled_fact = shuffled[:n_f]
        shuffled_myth = shuffled[n_f:]

        grn = self._fit_grn(shuffled_fact)
        factual_scores, myth_scores = self._scores_from_grn(grn, shuffled_fact, shuffled_myth)
        d_prime = compute_dprime(factual_scores, myth_scores)

        return {
            "d_prime": float(d_prime),
            "passed": abs(d_prime) < 0.5,
        }

    def test_random_V(self, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor) -> Dict:
        """
        Use random orthonormal basis instead of learned GRN subspace.
        Expect near-zero separation.
        """
        hidden_dim = self.config.hidden_dim
        k = self.config.n_concepts

        # Random basis
        random_matrix = torch.randn(hidden_dim, k)
        Q, _ = torch.linalg.qr(random_matrix)

        def random_score(h: torch.Tensor) -> float:
            h = h.float()
            norm_h = torch.linalg.norm(h) + 1e-8
            h_proj = (h @ Q) @ Q.T
            resid = h - h_proj
            resid_norm = torch.linalg.norm(resid)
            score = 1.0 - (resid_norm / norm_h)
            return float(score.item())

        factual_scores = [random_score(h) for h in fact_hiddens]
        myth_scores = [random_score(h) for h in myth_hiddens]
        d_prime = compute_dprime(factual_scores, myth_scores)

        return {
            "d_prime": float(d_prime),
            "passed": abs(d_prime) < 0.5,
        }

    def test_inverted_calibration(self, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor) -> Dict:
        """
        Calibrate GRN on hallucination hiddens instead of factual.
        Expect negative d' (hallucinations look 'more grounded').
        """
        grn = self._fit_grn(myth_hiddens)
        factual_scores, myth_scores = self._scores_from_grn(grn, fact_hiddens, myth_hiddens)
        d_prime = compute_dprime(factual_scores, myth_scores)

        return {
            "d_prime": float(d_prime),
            "passed": d_prime < 0.0,
        }

    def test_cross_validation(self, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor) -> Dict:
        """
        Multiple random calibration splits; measure std of d' across splits.
        Expect std < 0.3.
        """
        n_f = fact_hiddens.shape[0]
        n_splits = min(self.config.n_splits, n_f)
        d_primes = []

        for _ in range(n_splits):
            # Random 70% of factual for calibration
            idx = torch.randperm(n_f)
            n_calib = max(2, int(0.7 * n_f))
            calib_idx = idx[:n_calib]
            calib = fact_hiddens[calib_idx]

            grn = self._fit_grn(calib)
            factual_scores, myth_scores = self._scores_from_grn(grn, fact_hiddens, myth_hiddens)
            d_primes.append(compute_dprime(factual_scores, myth_scores))

        d_primes = np.array(d_primes, dtype=np.float32)
        mean_d = float(d_primes.mean())
        std_d = float(d_primes.std())

        return {
            "mean_d_prime": mean_d,
            "std_d_prime": std_d,
            "passed": std_d < 0.3,
        }

    def run_all_validations(self, fact_hiddens: torch.Tensor, myth_hiddens: torch.Tensor) -> Dict:
        """
        Run all validation tests and aggregate results.
        """
        results_label = self.test_label_shuffle(fact_hiddens, myth_hiddens)
        results_random = self.test_random_V(fact_hiddens, myth_hiddens)
        results_inverted = self.test_inverted_calibration(fact_hiddens, myth_hiddens)
        results_cv = self.test_cross_validation(fact_hiddens, myth_hiddens)

        all_passed = (
            results_label["passed"]
            and results_random["passed"]
            and results_inverted["passed"]
            and results_cv["passed"]
        )

        return {
            "label_shuffle": results_label,
            "random_V": results_random,
            "inverted": results_inverted,
            "cross_val": results_cv,
            "all_passed": all_passed,
        }
