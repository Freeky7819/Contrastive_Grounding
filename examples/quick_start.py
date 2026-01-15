"""
Quick Start Example
==================

Simple example showing how to use GRN for hallucination detection.
"""

import torch
from grn import GRNContrastive

# Example: You have extracted hidden states from your model
# factual_h: [N_f, hidden_dim] - hidden states from factual answers
# halluc_h: [N_h, hidden_dim] - hidden states from hallucinated answers

# Simulate some example data (replace with your actual hidden states)
hidden_dim = 4096
n_factual = 100
n_halluc = 100

# In practice, you would extract these from your model:
# factual_h = extract_hiddens(model, factual_prompts, layer_idx)
# halluc_h = extract_hiddens(model, halluc_prompts, layer_idx)

# For demonstration, we'll use random tensors
factual_h = torch.randn(n_factual, hidden_dim)
halluc_h = torch.randn(n_halluc, hidden_dim)

# Fit GRN
print("Fitting GRN...")
grn = GRNContrastive()
grn.fit(factual_h, halluc_h)
print(f"Direction norm: {grn.direction.norm().item():.4f}")
print(f"Scale: {grn.scale:.4f}")

# Score a new hidden state
test_h = torch.randn(hidden_dim)
score = grn.get_score(test_h)
print(f"\nTest hidden state score: {score:.4f}")
print("(Higher = more factual)")

# Score a batch
test_batch = torch.randn(10, hidden_dim)
scores = grn.get_score(test_batch)
print(f"\nBatch scores shape: {scores.shape}")
print(f"Mean score: {scores.mean().item():.4f}")
