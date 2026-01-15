# Contrastive Grounding - Hallucination Detection

A geometric approach to detecting hallucinations in language models using hidden state representations.

## Overview

GRN (Geometric Resonance Network) detects hallucinations by analyzing how hidden states lie in a learned "knowledge subspace". The method achieves **AUROC > 0.93** on TruthfulQA, outperforming baselines like softmax confidence, entropy, and logprob.

### Key Features

- **Contrastive Direction**: Directly optimizes separation between factual and hallucinated hidden states
- **Multi-layer Ensemble**: Combines signals across multiple transformer layers for robust detection
- **Validation Suite**: Comprehensive tests to ensure the signal is not an artefact
- **Steering Intervention**: Can modify hidden states during generation to enhance truthfulness

## Installation

```bash
pip install torch transformers datasets scikit-learn matplotlib numpy
```

## Quick Start

```python
from grn import GRNContrastive
import torch

# Load your model and extract hidden states
# factual_h: [N_f, hidden_dim] - hidden states from factual answers
# halluc_h: [N_h, hidden_dim] - hidden states from hallucinated answers

# Fit GRN
grn = GRNContrastive()
grn.fit(factual_h, halluc_h)

# Score a new hidden state
score = grn.get_score(h_new)  # Higher = more factual
```

## Benchmark

Run the full TruthfulQA benchmark:

```bash
python scripts/benchmark.py --model mistralai/Mistral-7B-v0.1 --calibration_n 1000
```

### Options

- `--model`: Model name (default: `mistralai/Mistral-7B-v0.1`)
- `--layer`: Layer index (default: 50% depth)
- `--calibration_n`: Number of calibration pairs (default: 1000)
- `--max_test`: Maximum test samples (default: 2000)
- `--steering`: Enable steering intervention
- `--steering_repe`: Use RepE-style calibration for steering
- `--multi_dataset`: Cross-dataset evaluation

## Results

On TruthfulQA (Mistral-7B):

| Method | AUROC | d' |
|--------|-------|-----|
| Ensemble Layers | **0.9326** | 1.87 |
| HARP Classifier (n=64) | 0.9226 | 2.19 |
| Contrastive Simple | 0.849 | 1.26 |
| Softmax (baseline) | 0.381 | -0.40 |

## Methods

1. **Contrastive Simple**: Mean difference direction between factual and hallucinated hidden states
2. **Contrastive PCA**: Multi-direction separation via PCA on difference matrix
3. **HARP Classifier**: Logistic regression on projected subspace
4. **Multi-layer Ensemble**: Average scores across multiple layers

## Validation

All methods pass validation tests:
- ✅ Label shuffle: d' → ~0
- ✅ Random V: d' → ~0
- ✅ Inverted calibration: d' < 0
- ✅ Cross-validation: CV std < 0.3

## Citation

If you use this code, please cite:

```bibtex
@misc{Contrastive Grounding - Hallucination Detection,
  title={Contrastive Grounding - Hallucination Detection},
  author={Damjan Žakelj},
  year={2026},
  url={https://github.com/Freeky7819/Contrastive_Grounding}
}
```

## License

MIT License - see LICENSE file for details.
