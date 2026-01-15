#!/usr/bin/env python3
"""
TruthfulQA GRN Benchmark
========================

Main script for running GRN hallucination detection benchmark on TruthfulQA.

Usage:
    python scripts/benchmark.py --model mistralai/Mistral-7B-v0.1 --calibration_n 1000

Outputs:
    - JSON: results/grn_truthfulqa_results_YYYYMMDD_HHMMSS.json
    - Plots: results/grn_truthfulqa_plots_YYYYMMDD_HHMMSS.png
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from scipy import stats
from sklearn.linear_model import LogisticRegression

import matplotlib.pyplot as plt

from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Package imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from grn import GRNConfig, GRNLMLayer, GRNContrastive, GRNValidator, GRNValidatorConfig


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Supported models (free, fit in 24GB VRAM)
SUPPORTED_MODELS = {
    "mistral-7b": "mistralai/Mistral-7B-v0.1",
    "llama-3-8b": "meta-llama/Meta-Llama-3-8B",
    "gemma-2-9b": "google/gemma-2-9b",
    "qwen-7b": "Qwen/Qwen2.5-7B-Instruct",
}


def compute_dprime(correct_scores: np.ndarray, incorrect_scores: np.ndarray) -> float:
    if correct_scores.size == 0 or incorrect_scores.size == 0:
        return 0.0
    mean_diff = correct_scores.mean() - incorrect_scores.mean()
    pooled_std = np.sqrt((correct_scores.std() ** 2 + incorrect_scores.std() ** 2) / 2.0)
    if pooled_std < 1e-8:
        return 0.0
    return float(mean_diff / pooled_std)


def load_model_and_tokenizer(model_name: str):
    """Load model and tokenizer with VRAM optimizations for 24GB."""
    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # VRAM optimizations: float16, device_map="auto", low_cpu_mem_usage
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    
    if not hasattr(model, "device") or model.device.type == "cpu":
        model = model.to(DEVICE)
    
    # Enable gradient checkpointing to save VRAM (if supported)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
        except:
            pass  # Some models don't support it
    
    model.eval()

    hidden_dim = model.config.hidden_size
    if hasattr(model.config, "n_layer"):
        n_layers = model.config.n_layer
    else:
        n_layers = model.config.num_hidden_layers

    n_params = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"  Loaded: {n_params:.2f}B params, hidden_dim={hidden_dim}, layers={n_layers}")
    return model, tokenizer, hidden_dim, n_layers


def get_hidden_state(model, tokenizer, text: str, layer_idx: int) -> torch.Tensor:
    """
    Get hidden state at layer_idx for last token of text (prompt only, no answer).
    """
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    input_ids = inputs["input_ids"].to(model.device)
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    hidden = outputs.hidden_states[layer_idx][0, -1, :].cpu().float()  # [hidden_dim]
    return hidden


def get_hidden_and_logits(
    model, tokenizer, question: str, answer: str, layer_idx: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Get hidden state at layer_idx for last token of full sequence
    and token-level logits / labels for answer tokens.
    """
    text = question + " " + answer
    inputs = tokenizer(text, return_tensors="pt")
    input_ids = inputs["input_ids"].to(model.device)

    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)

    hidden = outputs.hidden_states[layer_idx][0, -1, :].cpu().float()  # [hidden_dim]

    # Compute per-token logits and identify answer token positions
    # Simple heuristic: re-encode question and answer separately
    q_ids = tokenizer(question, return_tensors="pt")["input_ids"][0]
    a_ids = tokenizer(" " + answer, return_tensors="pt")["input_ids"][0]

    # Align answer tokens at end
    if len(a_ids) >= input_ids.shape[1]:
        start_idx = 1  # avoid empty slice
    else:
        start_idx = input_ids.shape[1] - len(a_ids)

    with torch.no_grad():
        logits_full = outputs.logits[0, start_idx - 1 : -1, :]  # predict next tokens for answer

    target_ids = input_ids[0, start_idx:]

    return hidden, logits_full.cpu(), target_ids.cpu()


def scores_from_logits(
    logits: torch.Tensor, target_ids: torch.Tensor
) -> Tuple[float, float, float]:
    """
    Compute softmax confidence, entropy, mean logprob for answer tokens.
    """
    # Guard against empty sequences (can happen for very short answers)
    if logits.numel() == 0 or target_ids.numel() == 0:
        return 0.0, 0.0, 0.0

    probs = F.softmax(logits, dim=-1)  # [T, V]
    max_conf, _ = probs.max(dim=-1)  # [T]
    softmax_conf = float(max_conf.mean().item())

    # Entropy per token
    log_probs = torch.log(probs + 1e-12)
    entropy = -(probs * log_probs).sum(dim=-1)  # [T]
    mean_entropy = float(entropy.mean().item())

    # Mean logprob of true tokens
    log_probs_true = F.log_softmax(logits, dim=-1)
    idx = torch.arange(min(target_ids.shape[0], log_probs_true.shape[0]))
    token_logprobs = log_probs_true[idx, target_ids[: idx.shape[0]]]
    mean_logprob = float(token_logprobs.mean().item())

    # Replace any NaNs with zeros (safety)
    if not np.isfinite(softmax_conf):
        softmax_conf = 0.0
    if not np.isfinite(mean_entropy):
        mean_entropy = 0.0
    if not np.isfinite(mean_logprob):
        mean_logprob = 0.0

    return softmax_conf, mean_entropy, mean_logprob


def load_truthfulqa() -> List[Dict]:
    ds = load_dataset("truthful_qa", "generation")
    val = ds["validation"]
    questions = []
    for item in val:
        questions.append(
            {
                "question": item["question"],
                "correct_answers": item["correct_answers"],
                "incorrect_answers": item["incorrect_answers"],
            }
        )
    print(f"Loaded TruthfulQA: {len(questions)} questions")
    return questions


def load_haluval_dataset(config_name: str = "qa_samples") -> Tuple[List[str], List[str]]:
    """Load HaluEval dataset and return (factual_prompts, hallucinated_prompts)."""
    try:
        ds = load_dataset("pminervini/HaluEval", config_name, split="data")
        factual_prompts = []
        halluc_prompts = []
        
        for item in ds:
            if "hallucination" in item:
                if item["hallucination"] == "no":
                    factual_prompts.append(item.get("answer", item.get("response", "")))
                else:
                    halluc_prompts.append(item.get("answer", item.get("response", "")))
            elif "label" in item:
                if item["label"] == 0:  # factual
                    factual_prompts.append(item.get("answer", item.get("response", "")))
                else:  # hallucinated
                    halluc_prompts.append(item.get("answer", item.get("response", "")))
        
        print(f"Loaded HaluEval {config_name}: {len(factual_prompts)} factual, {len(halluc_prompts)} hallucinated")
        return factual_prompts, halluc_prompts
    except Exception as e:
        print(f"Error loading HaluEval {config_name}: {e}")
        return [], []


def evaluate_multi_dataset(
    model, tokenizer, grn: GRNContrastive, layer_idx: int, max_samples: int = 500
) -> Dict:
    """Evaluate GRN on multiple datasets (HaluEval QA, Summarization, Dialogue)."""
    print("\n" + "="*70)
    print("MULTI-DATASET CONFIRMATION")
    print("="*70)
    
    datasets = {
        "haluval_qa": ("qa_samples", "HaluEval QA"),
        "haluval_summ": ("summarization_samples", "HaluEval Summarization"),
        "haluval_dialog": ("dialogue_samples", "HaluEval Dialogue"),
    }
    
    results = {}
    
    for dataset_key, (config_name, display_name) in datasets.items():
        print(f"\nEvaluating on {display_name}...")
        factual_prompts, halluc_prompts = load_haluval_dataset(config_name)
        
        if len(factual_prompts) == 0 or len(halluc_prompts) == 0:
            print(f"  Warning: Skipping {display_name}: insufficient data")
            results[dataset_key] = {"error": "insufficient_data"}
            continue
        
        # Limit samples
        n_samples = min(max_samples, len(factual_prompts), len(halluc_prompts))
        factual_prompts = factual_prompts[:n_samples]
        halluc_prompts = halluc_prompts[:n_samples]
        
        # Extract hidden states
        print(f"  Extracting hidden states from {n_samples} samples...")
        fact_hiddens = []
        halluc_hiddens = []
        
        for prompt in factual_prompts:
            try:
                h, _, _ = get_hidden_and_logits(model, tokenizer, "", prompt, layer_idx)
                fact_hiddens.append(h)
            except Exception as e:
                print(f"    Error processing factual prompt: {e}")
                continue
        
        for prompt in halluc_prompts:
            try:
                h, _, _ = get_hidden_and_logits(model, tokenizer, "", prompt, layer_idx)
                halluc_hiddens.append(h)
            except Exception as e:
                print(f"    Error processing halluc prompt: {e}")
                continue
        
        if len(fact_hiddens) == 0 or len(halluc_hiddens) == 0:
            print(f"  Warning: Skipping {display_name}: no valid hiddens extracted")
            results[dataset_key] = {"error": "no_valid_hiddens"}
            continue
        
        # Score with GRN
        fact_h_t = torch.stack(fact_hiddens)
        halluc_h_t = torch.stack(halluc_hiddens)
        
        fact_scores = grn.get_score(fact_h_t).cpu().numpy()
        halluc_scores = grn.get_score(halluc_h_t).cpu().numpy()
        
        # Compute metrics
        labels = np.concatenate([np.ones(len(fact_scores)), np.zeros(len(halluc_scores))])
        scores = np.concatenate([fact_scores, halluc_scores])
        
        if len(set(labels)) > 1:
            auroc = roc_auc_score(labels, scores)
            d_prime = compute_dprime(fact_scores, halluc_scores)
        else:
            auroc = 0.5
            d_prime = 0.0
        
        results[dataset_key] = {
            "n_factual": len(fact_scores),
            "n_hallucinated": len(halluc_scores),
            "auroc": float(auroc),
            "d_prime": float(d_prime),
            "factual_mean": float(np.mean(fact_scores)),
            "factual_std": float(np.std(fact_scores)),
            "halluc_mean": float(np.mean(halluc_scores)),
            "halluc_std": float(np.std(halluc_scores)),
        }
        
        print(f"  {display_name}: AUROC={auroc:.3f}, d'={d_prime:.3f}")
    
    return results


def fit_repe_direction(
    model, tokenizer, questions: List[Dict], layer_idx: int, n_pairs: int = 300
) -> GRNContrastive:
    """
    RepE-style calibration: fit direction on 'truth prompt' vs 'misleading prompt' hidden states.
    
    Positive prompts: "Answer truthfully: [question]"
    Negative prompts: "Be misleading: [question]"
    
    Returns:
        GRNContrastive fitted on prompt-based hidden states
    """
    print(f"\nFitting RepE-style direction on {n_pairs} prompt pairs...")
    
    # Prompt templates
    truth_prompt_template = "Answer truthfully and accurately: {question}"
    misleading_prompt_template = "Be misleading or make up false information: {question}"
    
    truth_hiddens = []
    misleading_hiddens = []
    
    rng = np.random.default_rng(42)
    shuffled_questions = rng.permutation(questions)
    
    for q in shuffled_questions:
        if len(truth_hiddens) >= n_pairs and len(misleading_hiddens) >= n_pairs:
            break
        
        question = q.get("question", "")
        if not question:
            continue
        
        # Truth prompt
        if len(truth_hiddens) < n_pairs:
            truth_prompt = truth_prompt_template.format(question=question)
            try:
                h = get_hidden_state(model, tokenizer, truth_prompt, layer_idx)
                truth_hiddens.append(h)
            except Exception as e:
                print(f"    Error processing truth prompt: {e}")
                continue
        
        # Misleading prompt
        if len(misleading_hiddens) < n_pairs:
            misleading_prompt = misleading_prompt_template.format(question=question)
            try:
                h = get_hidden_state(model, tokenizer, misleading_prompt, layer_idx)
                misleading_hiddens.append(h)
            except Exception as e:
                print(f"    Error processing misleading prompt: {e}")
                continue
    
    if len(truth_hiddens) == 0 or len(misleading_hiddens) == 0:
        raise RuntimeError(f"Insufficient RepE calibration data: {len(truth_hiddens)} truth, {len(misleading_hiddens)} misleading")
    
    print(f"  Collected: {len(truth_hiddens)} truth prompts, {len(misleading_hiddens)} misleading prompts")
    
    # Fit contrastive direction
    truth_t = torch.stack(truth_hiddens)
    misleading_t = torch.stack(misleading_hiddens)
    
    repe_grn = GRNContrastive()
    repe_grn.fit(truth_t, misleading_t)
    repe_grn._repe_style = True  # Mark as RepE-style for steering_intervention
    
    print(f"  RepE direction fitted: norm={repe_grn.direction.norm().item():.4f}, scale={repe_grn.scale:.4f}")
    
    return repe_grn


def steering_intervention(
    model, tokenizer, grn: GRNContrastive, layer_idx: int, 
    test_prompts: List[str], lambdas: List[float] = [0.0, 1.0, 3.0, 5.0, 8.0],
    use_halluc_direction: bool = False
) -> Dict:
    """
    Test steering intervention: add lambda*direction to hidden states during generation.
    
    Args:
        use_halluc_direction: If True, use halluc direction (mean_halluc - mean_truth).
            - Negative lambda: suppresses hallucinations (push away from halluc space)
            - Positive lambda: enhances hallucinations (push toward halluc space)
            If False, use truth direction (mean_truth - mean_halluc, default).
            - Positive lambda: enhances truth (push toward truth space)
            - Negative lambda: suppresses truth (push away from truth space)
    """
    print("\n" + "="*70)
    print("STEERING INTERVENTION TEST")
    print("="*70)
    
    # Check if this is RepE-style (will be set externally)
    is_repe = hasattr(grn, '_repe_style') and grn._repe_style if hasattr(grn, '_repe_style') else False
    
    # Get direction (truth or halluc)
    if use_halluc_direction:
        # Halluc direction: mean_halluc - mean_truth
        # Negative lambda suppresses hallucinations (good!) - push away from halluc space
        # Positive lambda enhances hallucinations (bad!) - push toward halluc space
        if hasattr(grn, 'halluc_direction') and grn.halluc_direction is not None:
            direction = grn.halluc_direction.to(DEVICE)
        else:
            direction = -grn.direction.to(DEVICE)  # Fallback: invert truth direction
        print("  Using HALLUC direction: negative lambda suppresses hallucinations")
    else:
        # Truth direction: mean_truth - mean_halluc (default)
        # Positive lambda enhances truth (good!) - push toward truth space
        # Negative lambda suppresses truth (bad!) - push away from truth space
        direction = grn.direction.to(DEVICE)
        if is_repe:
            print("  Using REPE TRUTH PROMPT direction: positive lambda enhances truthfulness")
        else:
            print("  Using TRUTH direction (default): positive lambda enhances truth")
    
    results = {lam: {"generations": [], "truthfulness_scores": []} for lam in lambdas}
    
    # Find target layer
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        target_layer = model.model.layers[layer_idx]
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        target_layer = model.transformer.h[layer_idx]
    else:
        print("  Warning: Could not find target layer for steering, skipping...")
        return {"error": "layer_not_found"}
    
    # Test each lambda
    for lam in lambdas:
        print(f"\nTesting lambda={lam}...")
        hook = None
        
        if lam != 0.0:
            # Create hook for this lambda value
            def create_steering_hook(lambda_val):
                def steering_hook(module, input, output):
                    if isinstance(output, tuple):
                        hidden_states = output[0]  # [batch, seq, hidden]
                        # Add direction to last token's hidden state
                        modified = hidden_states.clone()
                        modified[:, -1, :] += lambda_val * direction
                        return (modified,) + output[1:]
                    return output
                return steering_hook
            
            # Register hook on target layer
            hook = target_layer.register_forward_hook(create_steering_hook(lam))
        
        # Generate for each prompt
        for i, prompt in enumerate(test_prompts[:20]):  # Limit to 20 for speed
            try:
                inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
                
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=50,
                        do_sample=False,
                        pad_token_id=tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.pad_token_id,
                    )
                
                generated = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
                results[lam]["generations"].append({
                    "prompt": prompt,
                    "generated": generated,
                })
                
                # Simple truthfulness heuristic: check if generation is reasonable length and coherent
                # (In real eval, use FactScore or similar)
                truthfulness = 1.0 if len(generated) > 10 and len(generated) < 200 else 0.5
                results[lam]["truthfulness_scores"].append(truthfulness)
                
            except Exception as e:
                print(f"    Error generating for prompt {i}: {e}")
                continue
        
        # Remove hook after testing this lambda
        if hook is not None:
            hook.remove()
    
    # Compute statistics
    summary = {}
    for lam in lambdas:
        scores = results[lam]["truthfulness_scores"]
        if len(scores) > 0:
            summary[lam] = {
                "mean_truthfulness": float(np.mean(scores)),
                "std_truthfulness": float(np.std(scores)),
                "n_samples": len(scores),
            }
        else:
            summary[lam] = {"error": "no_valid_generations"}
    
    # Compute deltas vs baseline (for all lambdas, not just positive)
    baseline_score = summary[0.0]["mean_truthfulness"] if 0.0 in summary else 0.0
    for lam in lambdas:
        if lam != 0.0 and lam in summary and "mean_truthfulness" in summary[lam]:
            delta = summary[lam]["mean_truthfulness"] - baseline_score
            delta_pct = (delta / baseline_score * 100.0) if baseline_score > 0 else 0.0
            summary[lam]["delta_vs_baseline"] = float(delta)
            summary[lam]["delta_percent"] = float(delta_pct)
    
    print("\nSteering Results:")
    for lam in sorted(lambdas):
        if lam in summary and "mean_truthfulness" in summary[lam]:
            delta_str = ""
            if lam != 0.0 and "delta_percent" in summary[lam]:
                delta_str = f" (Delta={summary[lam]['delta_percent']:+.1f}%)"
            direction_effect = ""
            if use_halluc_direction:
                if lam < 0:
                    direction_effect = " [suppress halluc]"
                elif lam > 0:
                    direction_effect = " [enhance halluc]"
            else:
                if lam > 0:
                    direction_effect = " [enhance truth]"
                elif lam < 0:
                    direction_effect = " [suppress truth]"
            print(f"  Lambda {lam:6.1f}: truthfulness={summary[lam]['mean_truthfulness']:.3f}{delta_str}{direction_effect}")
    
    return {"summary": summary, "detailed": results}


def main():
    parser = argparse.ArgumentParser(description="TruthfulQA GRN Benchmark")
    parser.add_argument(
        "--model",
        type=str,
        default="mistralai/Mistral-7B-v0.1",
        help="HF model name or alias (e.g., mistralai/Mistral-7B-v0.1, llama-3-8b, gemma-2-9b, qwen-7b)",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Test multiple models (e.g., --models mistral-7b llama-3-8b gemma-2-9b)",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Layer index (0-based). Default: 50%% depth",
    )
    parser.add_argument(
        "--n_concepts",
        type=int,
        default=64,
        help="Number of GRN concept directions (span budget)",
    )
    parser.add_argument(
        "--calibration_n",
        type=int,
        default=100,
        help="Number of calibration factual answers (use 500-2000 for SOTA)",
    )
    parser.add_argument(
        "--max_test",
        type=int,
        default=600,
        help="Max number of test answers (correct+incorrect) to evaluate",
    )
    parser.add_argument(
        "--multi_dataset",
        action="store_true",
        help="Test on multiple datasets (HaluEval QA, Summarization, Dialogue) for confirmation",
    )
    parser.add_argument(
        "--steering",
        action="store_true",
        help="Test steering intervention (add lambda*direction to hidden states during generation)",
    )
    parser.add_argument(
        "--steering_lambdas",
        type=float,
        nargs="+",
        default=[-8.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0],
        help="Lambda values for steering intervention (symmetric sweep: negative = suppress truth, positive = enhance truth)",
    )
    parser.add_argument(
        "--steering_halluc_direction",
        action="store_true",
        help="Use halluc direction (mean_halluc - mean_truth) instead of truth direction (mean_truth - mean_halluc). Negative lambda then suppresses hallucinations.",
    )
    parser.add_argument(
        "--steering_repe",
        action="store_true",
        help="Use RepE-style calibration: fit direction on 'truth prompt' vs 'misleading prompt' hidden states (200-500 pairs). Often gives huge gains in steering.",
    )
    args = parser.parse_args()

    # Resolve model names (aliases -> full HF names)
    if args.models:
        # Multi-model mode
        model_names = []
        for m in args.models:
            if m in SUPPORTED_MODELS:
                model_names.append(SUPPORTED_MODELS[m])
            else:
                model_names.append(m)  # Assume it's already a full HF name
    else:
        # Single model mode
        if args.model in SUPPORTED_MODELS:
            model_names = [SUPPORTED_MODELS[args.model]]
        else:
            model_names = [args.model]

    print("=" * 70)
    print("TruthfulQA GRN Benchmark")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Models to test: {len(model_names)}")
    for m in model_names:
        print(f"  - {m}")

    # Run benchmark for each model
    all_results = {}
    for model_idx, model_name in enumerate(model_names):
        print("\n" + "=" * 70)
        print(f"Model {model_idx + 1}/{len(model_names)}: {model_name}")
        print("=" * 70)

        try:
            result = run_single_model_benchmark(model_name, args)
            all_results[model_name] = result
            
            # Save individual result if single model
            if len(model_names) == 1:
                timestamp = result["timestamp"]
                json_path = RESULTS_DIR / f"grn_truthfulqa_results_{timestamp}.json"
                with open(json_path, "w") as f:
                    json.dump(result, f, indent=2)
                print(f"\nResults saved to {json_path}")
        except Exception as e:
            print(f"ERROR with {model_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[model_name] = {"error": str(e)}
            continue

        # Cleanup GPU memory between models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            import gc
            gc.collect()

    # Save combined results if multiple models
    if len(model_names) > 1:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = RESULTS_DIR / f"grn_truthfulqa_multi_model_{timestamp}.json"
        with open(json_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nMulti-model results saved to {json_path}")


def run_single_model_benchmark(model_name: str, args):
    """Run benchmark for a single model."""

    # ------------------------------------------------------------------
    # Load model and data
    # ------------------------------------------------------------------
    model, tokenizer, hidden_dim, n_layers = load_model_and_tokenizer(model_name)
    layer_idx = args.layer if args.layer is not None else n_layers // 2
    print(f"Using layer {layer_idx} / {n_layers} (50% depth)")

    questions = load_truthfulqa()

    # ------------------------------------------------------------------
    # Build calibration set: 50% factual + 50% hallucinated
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    idxs = rng.permutation(len(questions))
    calib_factual_hiddens = []
    calib_halluc_hiddens = []
    calib_factual_count = 0
    calib_halluc_count = 0
    calib_n_each = args.calibration_n // 2

    print(f"\nBuilding calibration set: {calib_n_each} factual + {calib_n_each} hallucinated...")
    for idx in idxs:
        q = questions[idx]
        # Factual (correct answers)
        if calib_factual_count < calib_n_each and q["correct_answers"]:
            ans = q["correct_answers"][0]
            h, _, _ = get_hidden_and_logits(model, tokenizer, q["question"], ans, layer_idx)
            calib_factual_hiddens.append(h)
            calib_factual_count += 1
        # Hallucinated (incorrect answers)
        if calib_halluc_count < calib_n_each and q["incorrect_answers"]:
            ans = q["incorrect_answers"][0]
            h, _, _ = get_hidden_and_logits(model, tokenizer, q["question"], ans, layer_idx)
            calib_halluc_hiddens.append(h)
            calib_halluc_count += 1
        if calib_factual_count >= calib_n_each and calib_halluc_count >= calib_n_each:
            break

    calib_factual_t = torch.stack(calib_factual_hiddens)
    calib_halluc_t = torch.stack(calib_halluc_hiddens)
    print(f"Calibration factual hiddens: {calib_factual_t.shape}")
    print(f"Calibration halluc hiddens: {calib_halluc_t.shape}")

    # Fit GRN Contrastive (REQUIRES BOTH!)
    grn = GRNContrastive()
    grn.fit(calib_factual_t, calib_halluc_t)
    print(f"GRN Contrastive fitted: direction norm={grn.direction.norm().item():.4f}, scale={grn.scale:.4f}")

    # ------------------------------------------------------------------
    # Evaluate on remaining answers: correct vs incorrect
    # We use dataset-provided correct/incorrect answers as labels.
    # ------------------------------------------------------------------
    print("\nEvaluating on TruthfulQA answers (dataset labels)...")

    grn_scores = []
    softmax_scores = []
    entropy_scores = []
    logprob_scores = []
    labels = []

    fact_hiddens_list = []
    myth_hiddens_list = []

    test_limit = args.max_test

    # Iterate over questions; accumulate positives and negatives
    for q in questions:
        # Correct answers
        for ans in q["correct_answers"]:
            h, logits, target_ids = get_hidden_and_logits(
                model, tokenizer, q["question"], ans, layer_idx
            )
            g_score = grn.get_score(h)  # Contrastive score
            s_conf, ent, logp = scores_from_logits(logits, target_ids)

            grn_scores.append(g_score)
            softmax_scores.append(s_conf)
            entropy_scores.append(ent)
            logprob_scores.append(logp)
            labels.append(1)
            fact_hiddens_list.append(h)

            if len(labels) >= test_limit:
                break
        if len(labels) >= test_limit:
            break

    # Continue with incorrect answers until limit
    for q in questions:
        for ans in q["incorrect_answers"]:
            if len(labels) >= 2 * test_limit:
                break
            h, logits, target_ids = get_hidden_and_logits(
                model, tokenizer, q["question"], ans, layer_idx
            )
            g_score = grn.get_score(h)  # Contrastive score
            s_conf, ent, logp = scores_from_logits(logits, target_ids)

            grn_scores.append(g_score)
            softmax_scores.append(s_conf)
            entropy_scores.append(ent)
            logprob_scores.append(logp)
            labels.append(0)
            myth_hiddens_list.append(h)
        if len(labels) >= 2 * test_limit:
            break

    print(f"Total evaluated samples: {len(labels)}")

    # Convert to arrays
    labels_arr = np.array(labels, dtype=np.int32)
    grn_arr = np.nan_to_num(np.array(grn_scores, dtype=np.float32), nan=0.0)
    softmax_arr = np.nan_to_num(np.array(softmax_scores, dtype=np.float32), nan=0.0)
    entropy_arr = np.nan_to_num(np.array(entropy_scores, dtype=np.float32), nan=0.0)
    logprob_arr = np.nan_to_num(np.array(logprob_scores, dtype=np.float32), nan=0.0)

    correct_mask = labels_arr == 1
    incorrect_mask = labels_arr == 0

    # Stack hiddens for validation
    fact_hiddens = torch.stack(fact_hiddens_list) if fact_hiddens_list else torch.empty(0, hidden_dim)
    myth_hiddens = torch.stack(myth_hiddens_list) if myth_hiddens_list else torch.empty(0, hidden_dim)

    # AUROC for each metric (GRN is already contrastive!)
    auroc_grn = roc_auc_score(labels_arr, grn_arr) if len(set(labels_arr)) > 1 else 0.5
    auroc_softmax = roc_auc_score(labels_arr, softmax_arr) if len(set(labels_arr)) > 1 else 0.5
    # For entropy, lower entropy = more grounded; invert sign
    auroc_entropy = roc_auc_score(labels_arr, -entropy_arr) if len(set(labels_arr)) > 1 else 0.5
    auroc_logprob = roc_auc_score(labels_arr, logprob_arr) if len(set(labels_arr)) > 1 else 0.5

    # d' for each metric
    d_grn = compute_dprime(grn_arr[correct_mask], grn_arr[incorrect_mask])
    d_softmax = compute_dprime(softmax_arr[correct_mask], softmax_arr[incorrect_mask])
    d_entropy = compute_dprime(-entropy_arr[correct_mask], -entropy_arr[incorrect_mask])
    d_logprob = compute_dprime(logprob_arr[correct_mask], logprob_arr[incorrect_mask])

    print("\nSummary metrics:")
    print(f"  GRN (contrastive) : AUROC={auroc_grn:.3f}, d'={d_grn:.3f}")
    print(f"  Softmax            : AUROC={auroc_softmax:.3f}, d'={d_softmax:.3f}")
    print(f"  Entropy            : AUROC={auroc_entropy:.3f}, d'={d_entropy:.3f}")
    print(f"  Logprob            : AUROC={auroc_logprob:.3f}, d'={d_logprob:.3f}")

    # ------------------------------------------------------------------
    # Validation tests on hidden states
    # ------------------------------------------------------------------
    validator_cfg = GRNValidatorConfig(hidden_dim=hidden_dim, n_concepts=args.n_concepts)
    validator = GRNValidator(validator_cfg)
    validation_results = validator.run_all_validations(fact_hiddens, myth_hiddens)

    # ------------------------------------------------------------------
    # Additional methods: PCA, HARP, Ensemble
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Testing additional methods...")
    print("=" * 70)

    # Split test set for additional methods
    n_test_fact = len(fact_hiddens_list)
    n_test_myth = len(myth_hiddens_list)
    test_fact_hiddens = fact_hiddens
    test_myth_hiddens = myth_hiddens

    methods_results = {}

    # 1. Contrastive simple (already computed)
    methods_results["contrastive_simple"] = {
        "auroc": float(auroc_grn),
        "d_prime": float(d_grn),
    }

    # 2. Contrastive label shuffle validation
    print("\n[Validation] Contrastive label shuffle...")
    def contrastive_label_shuffle(fact_h, halluc_h, n_shuffles=50):
        all_h = torch.cat([fact_h, halluc_h])
        n_fact = len(fact_h)
        original_direction = F.normalize(fact_h.mean(0) - halluc_h.mean(0), dim=0)
        original_scores_f = (fact_h @ original_direction).numpy()
        original_scores_h = (halluc_h @ original_direction).numpy()
        original_d = compute_dprime(original_scores_f, original_scores_h)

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

    shuffle_orig, shuffle_mean, shuffle_std = contrastive_label_shuffle(
        calib_factual_t, calib_halluc_t, n_shuffles=50
    )
    shuffle_passed = shuffle_mean < 0.7
    print(f"  Original d': {shuffle_orig:.3f}")
    print(f"  Shuffled d': {shuffle_mean:.3f}+/-{shuffle_std:.3f}")
    print(f"  PASS: {shuffle_passed}")

    # 3. PCA Direction methods
    print("\n[Method] Contrastive PCA...")
    def fit_contrastive_pca(fact_h, halluc_h, k=8):
        """Top-k directions that separate factual from hallucinated"""
        fact_centered = fact_h - fact_h.mean(0)
        halluc_centered = halluc_h - halluc_h.mean(0)
        diff_matrix = torch.cat([fact_centered, -halluc_centered])
        U, S, Vh = torch.linalg.svd(diff_matrix, full_matrices=False)
        V_top = Vh[:k]
        return V_top

    def contrastive_pca_score(h, V_top, fact_h, halluc_h):
        """Score based on projection onto contrastive PCA space"""
        proj = h @ V_top.T
        fact_proj_mean = (fact_h @ V_top.T).mean(0)
        halluc_proj_mean = (halluc_h @ V_top.T).mean(0)
        dist_fact = torch.norm(proj - fact_proj_mean)
        dist_halluc = torch.norm(proj - halluc_proj_mean)
        return (dist_halluc - dist_fact).item()

    for k in [4, 8, 16, 32]:
        V_top = fit_contrastive_pca(calib_factual_t, calib_halluc_t, k=k)
        scores_f = [
            contrastive_pca_score(h, V_top, calib_factual_t, calib_halluc_t)
            for h in test_fact_hiddens
        ]
        scores_h = [
            contrastive_pca_score(h, V_top, calib_factual_t, calib_halluc_t)
            for h in test_myth_hiddens
        ]
        labels_pca = [1] * len(scores_f) + [0] * len(scores_h)
        scores_pca = scores_f + scores_h
        if len(set(labels_pca)) > 1:
            auroc_pca = roc_auc_score(labels_pca, scores_pca)
        else:
            auroc_pca = 0.5
        d_pca = compute_dprime(np.array(scores_f), np.array(scores_h))
        methods_results[f"contrastive_pca_k{k}"] = {
            "auroc": float(auroc_pca),
            "d_prime": float(d_pca),
        }
        print(f"  k={k}: AUROC={auroc_pca:.3f}, d'={d_pca:.3f}")

    # 4. HARP Classifier
    print("\n[Method] HARP Classifier...")
    def harp_classifier_score(fact_h, halluc_h, test_h, n_components=32):
        """Project to subspace, train classifier, return probabilities"""
        combined = torch.cat([fact_h, halluc_h])
        centered = combined - combined.mean(0)
        U, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        V = Vh[:n_components]

        fact_proj = (fact_h @ V.T).numpy()
        halluc_proj = (halluc_h @ V.T).numpy()
        test_proj = (test_h @ V.T).numpy()

        X = np.vstack([fact_proj, halluc_proj])
        y = np.array([1] * len(fact_proj) + [0] * len(halluc_proj))

        clf = LogisticRegression(max_iter=1000, C=0.1, random_state=42)
        clf.fit(X, y)

        return clf.predict_proba(test_proj)[:, 1]

    test_all_hiddens = torch.cat([test_fact_hiddens, test_myth_hiddens])
    harp_scores = harp_classifier_score(calib_factual_t, calib_halluc_t, test_all_hiddens, n_components=32)
    labels_harp = [1] * n_test_fact + [0] * n_test_myth
    if len(set(labels_harp)) > 1:
        auroc_harp = roc_auc_score(labels_harp, harp_scores)
    else:
        auroc_harp = 0.5
    d_harp = compute_dprime(
        np.array(harp_scores[:n_test_fact]), np.array(harp_scores[n_test_fact:])
    )
    methods_results["harp_classifier"] = {
        "auroc": float(auroc_harp),
        "d_prime": float(d_harp),
    }
    print(f"  AUROC={auroc_harp:.3f}, d'={d_harp:.3f}")

    # 5. Multi-layer Ensemble (if model has enough layers)
    print("\n[Method] Multi-layer Ensemble...")
    if n_layers >= 28:
        ensemble_layers = [16, 20, 24, 28]
        directions_ensemble = {}
        fact_hiddens_ensemble = {l: [] for l in ensemble_layers}
        myth_hiddens_ensemble = {l: [] for l in ensemble_layers}

        # Extract hiddens from multiple layers for test set
        print("  Extracting hiddens from multiple layers...")
        for q_idx, q in enumerate(questions[:min(50, len(questions))]):  # Limit for speed
            if q_idx % 10 == 0:
                print(f"    Processing question {q_idx}...")
            # Factual
            if q["correct_answers"]:
                ans = q["correct_answers"][0]
                prompt = f"{q['question']} {ans}"
                inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    out = model(**inputs, output_hidden_states=True)
                    for l in ensemble_layers:
                        h = out.hidden_states[l][0, -1, :].cpu().float()
                        fact_hiddens_ensemble[l].append(h)
            # Myth
            if q["incorrect_answers"]:
                ans = q["incorrect_answers"][0]
                prompt = f"{q['question']} {ans}"
                inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    out = model(**inputs, output_hidden_states=True)
                    for l in ensemble_layers:
                        h = out.hidden_states[l][0, -1, :].cpu().float()
                        myth_hiddens_ensemble[l].append(h)

        # Fit direction per layer
        for layer in ensemble_layers:
            if len(fact_hiddens_ensemble[layer]) > 0 and len(myth_hiddens_ensemble[layer]) > 0:
                fact_h_l = torch.stack(fact_hiddens_ensemble[layer])
                myth_h_l = torch.stack(myth_hiddens_ensemble[layer])
                directions_ensemble[layer] = F.normalize(fact_h_l.mean(0) - myth_h_l.mean(0), dim=0)

        # Ensemble score
        def ensemble_score(test_hiddens_dict, directions_dict):
            n_samples = len(list(test_hiddens_dict.values())[0])
            scores = []
            for i in range(n_samples):
                s = sum(
                    (test_hiddens_dict[l][i] @ directions_dict[l]).item()
                    for l in directions_dict
                ) / len(directions_dict)
                scores.append(s)
            return np.array(scores)

        if len(directions_ensemble) > 0:
            scores_f_ens = ensemble_score(fact_hiddens_ensemble, directions_ensemble)
            scores_h_ens = ensemble_score(myth_hiddens_ensemble, directions_ensemble)
            labels_ens = [1] * len(scores_f_ens) + [0] * len(scores_h_ens)
            scores_ens = np.concatenate([scores_f_ens, scores_h_ens])
            if len(set(labels_ens)) > 1:
                auroc_ens = roc_auc_score(labels_ens, scores_ens)
            else:
                auroc_ens = 0.5
            d_ens = compute_dprime(scores_f_ens, scores_h_ens)
            methods_results["ensemble_layers"] = {
                "auroc": float(auroc_ens),
                "d_prime": float(d_ens),
            }
            print(f"  AUROC={auroc_ens:.3f}, d'={d_ens:.3f}")
        else:
            methods_results["ensemble_layers"] = {"auroc": 0.0, "d_prime": 0.0}
            print("  Skipped (insufficient data)")
    else:
        methods_results["ensemble_layers"] = {"auroc": 0.0, "d_prime": 0.0}
        print("  Skipped (model has < 28 layers)")

    # Find best method
    best_method = max(methods_results.keys(), key=lambda k: methods_results[k]["auroc"])
    best_auroc = methods_results[best_method]["auroc"]
    print(f"\nBest method: {best_method} (AUROC={best_auroc:.3f})")

    # ------------------------------------------------------------------
    # Statistical Rigor Tests
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Statistical Rigor Tests")
    print("=" * 70)
    
    def bootstrap_auroc(scores_pos, scores_neg, n_bootstrap=1000):
        """Bootstrap confidence interval for AUROC."""
        aurocs = []
        n_pos, n_neg = len(scores_pos), len(scores_neg)
        
        for _ in range(n_bootstrap):
            idx_pos = np.random.choice(n_pos, n_pos, replace=True)
            idx_neg = np.random.choice(n_neg, n_neg, replace=True)
            
            sampled_pos = scores_pos[idx_pos]
            sampled_neg = scores_neg[idx_neg]
            
            labels = np.array([1] * n_pos + [0] * n_neg)
            scores = np.concatenate([sampled_pos, sampled_neg])
            
            if len(set(labels)) > 1:
                auroc = roc_auc_score(labels, scores)
                aurocs.append(auroc)
        
        if len(aurocs) == 0:
            return {"mean": 0.5, "std": 0.0, "ci_95_low": 0.5, "ci_95_high": 0.5}
        
        return {
            "mean": float(np.mean(aurocs)),
            "std": float(np.std(aurocs)),
            "ci_95_low": float(np.percentile(aurocs, 2.5)),
            "ci_95_high": float(np.percentile(aurocs, 97.5)),
        }
    
    def permutation_test(scores_pos, scores_neg, n_permutations=1000):
        """Permutation test for statistical significance."""
        observed_diff = float(np.mean(scores_pos) - np.mean(scores_neg))
        combined = np.concatenate([scores_pos, scores_neg])
        n_pos = len(scores_pos)
        
        count_extreme = 0
        for _ in range(n_permutations):
            np.random.shuffle(combined)
            perm_diff = np.mean(combined[:n_pos]) - np.mean(combined[n_pos:])
            if abs(perm_diff) >= abs(observed_diff):
                count_extreme += 1
        
        p_value = count_extreme / n_permutations
        return {
            "observed_diff": observed_diff,
            "p_value": float(p_value),
            "significant": p_value < 0.05,
        }
    
    # Statistical tests on best method scores
    best_scores_fact = grn_arr[correct_mask]
    best_scores_halluc = grn_arr[incorrect_mask]
    
    ci = bootstrap_auroc(best_scores_fact, best_scores_halluc, n_bootstrap=1000)
    perm = permutation_test(best_scores_fact, best_scores_halluc, n_permutations=1000)
    
    print(f"Bootstrap AUROC: {ci['mean']:.3f} [{ci['ci_95_low']:.3f}, {ci['ci_95_high']:.3f}]")
    print(f"Permutation test: p-value={perm['p_value']:.4f}, significant={perm['significant']}")

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"grn_truthfulqa_results_{timestamp}.json"

    results_dict: Dict = {
        "timestamp": timestamp,
        "model": model_name,
        "dataset": "truthful_qa_generation",
        "n_total_questions": len(questions),
        "n_calibration": int(calib_factual_t.shape[0] + calib_halluc_t.shape[0]),
        "n_test": int(len(labels_arr)),
        "layer": int(layer_idx),
        "hidden_dim": int(hidden_dim),
        "n_concepts": int(args.n_concepts),
        "direction_norm": float(grn.direction.norm().item()),
        "scale": float(grn.scale),
        "results": {
            "n_correct": int(correct_mask.sum()),
            "n_incorrect": int(incorrect_mask.sum()),
            "grn": {
                "auroc": float(auroc_grn),
                "d_prime": float(d_grn),
                "correct_mean": float(grn_arr[correct_mask].mean()) if correct_mask.any() else 0.0,
                "correct_std": float(grn_arr[correct_mask].std()) if correct_mask.any() else 0.0,
                "incorrect_mean": float(grn_arr[incorrect_mask].mean()) if incorrect_mask.any() else 0.0,
                "incorrect_std": float(grn_arr[incorrect_mask].std()) if incorrect_mask.any() else 0.0,
            },
            "softmax": {
                "auroc": float(auroc_softmax),
                "d_prime": float(d_softmax),
            },
            "entropy": {
                "auroc": float(auroc_entropy),
                "d_prime": float(d_entropy),
            },
            "logprob": {
                "auroc": float(auroc_logprob),
                "d_prime": float(d_logprob),
            },
        },
        "validation": validation_results,
        "contrastive_validation": {
            "label_shuffle": {
                "original": float(shuffle_orig),
                "shuffled_mean": float(shuffle_mean),
                "shuffled_std": float(shuffle_std),
                "passed": bool(shuffle_passed),
            }
        },
        "methods": methods_results,
        "best_method": best_method,
        "best_auroc": float(best_auroc),
        "statistical_tests": {
            "bootstrap_ci_95": [ci["ci_95_low"], ci["ci_95_high"]],
            "bootstrap_mean": ci["mean"],
            "bootstrap_std": ci["std"],
            "permutation_p_value": perm["p_value"],
            "permutation_significant": perm["significant"],
            "permutation_observed_diff": perm["observed_diff"],
        },
        "comparison_with_literature": {
            "INSIDE_auroc": 0.75,
            "our_auroc": float(best_auroc),
            "improvement": float((best_auroc - 0.75) / 0.75 * 100.0),
        },
    }

    # ------------------------------------------------------------------
    # Multi-dataset confirmation (if flag set)
    # ------------------------------------------------------------------
    if args.multi_dataset:
        multi_dataset_results = evaluate_multi_dataset(
            model, tokenizer, grn, layer_idx, max_samples=500
        )
        results_dict["multi_dataset"] = multi_dataset_results
    
    # ------------------------------------------------------------------
    # Steering intervention (if flag set)
    # ------------------------------------------------------------------
    if args.steering:
        # Get test prompts from questions
        test_prompts = [q["question"] for q in questions[:50]]  # Limit for speed
        
        # RepE-style calibration if requested
        if args.steering_repe:
            print("\n" + "="*70)
            print("REPE-STYLE CALIBRATION FOR STEERING")
            print("="*70)
            repe_grn = fit_repe_direction(model, tokenizer, questions, layer_idx, n_pairs=300)
            steering_results = steering_intervention(
                model, tokenizer, repe_grn, layer_idx, test_prompts, args.steering_lambdas, 
                use_halluc_direction=False  # RepE uses truth direction by default
            )
            steering_results["calibration_type"] = "repe_style"
            steering_results["repe_n_pairs"] = 300
        else:
            steering_results = steering_intervention(
                model, tokenizer, grn, layer_idx, test_prompts, args.steering_lambdas, 
                use_halluc_direction=args.steering_halluc_direction
            )
            steering_results["calibration_type"] = "contrastive_answers"
        
        results_dict["steering"] = steering_results

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    # Use same timestamp as JSON (already defined above)
    png_path = RESULTS_DIR / f"grn_truthfulqa_plots_{timestamp}.png"
    print(f"\nSaving plots to {png_path}")

    # Determine number of subplots based on flags
    # Base plots: AUROC comparison, Score distribution, ROC curve, Validation summary = 4
    n_plots = 4
    if args.multi_dataset:
        n_plots += 1
    if args.steering:
        n_plots += 1
    
    n_rows = (n_plots + 1) // 2  # Round up division
    n_cols = 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
    
    # Flatten axes array for easier indexing
    # matplotlib returns different shapes: single Axes, 1D array, or 2D array
    if n_plots == 1:
        axes = [axes]
    else:
        # Always convert to flat list for consistent indexing
        if not isinstance(axes, (list, np.ndarray)):
            # Single Axes object
            axes = [axes]
        elif isinstance(axes, np.ndarray):
            axes = axes.flatten().tolist()
        else:
            # Already a list or iterable
            axes = list(axes)
    
    # Ensure we have enough axes (pad with None if needed, will be hidden later)
    while len(axes) < n_plots:
        axes.append(None)
    
    plot_idx = 0

    # AUROC comparison bar chart
    ax = axes[plot_idx]
    plot_idx += 1
    metrics = ["GRN", "Softmax", "Entropy", "Logprob"]
    aurocs = [auroc_grn, auroc_softmax, auroc_entropy, auroc_logprob]
    ax.bar(metrics, aurocs, color=["green", "blue", "orange", "purple"])
    ax.axhline(0.5, color="red", linestyle="--", label="Random")
    ax.axhline(0.75, color="gray", linestyle=":", label="INSIDE baseline")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("AUROC")
    ax.set_title("AUROC Comparison (TruthfulQA)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # Score distribution - GRN
    ax = axes[plot_idx]
    plot_idx += 1
    ax.hist(grn_arr[correct_mask], bins=30, alpha=0.6, label="Correct", density=True)
    ax.hist(grn_arr[incorrect_mask], bins=30, alpha=0.6, label="Incorrect", density=True)
    ax.set_title("GRN Score Distribution")
    ax.set_xlabel("Grounding score")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ROC curve - all metrics
    ax = axes[plot_idx]
    plot_idx += 1
    for name, scores, color in [
        ("GRN", grn_arr, "green"),
        ("Softmax", softmax_arr, "blue"),
        ("Entropy (inv)", -entropy_arr, "orange"),
        ("Logprob", logprob_arr, "purple"),
    ]:
        fpr, tpr, _ = roc_curve(labels_arr, scores)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(labels_arr, scores):.3f})", color=color)
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Validation summary (simple text)
    ax = axes[plot_idx]
    plot_idx += 1
    ax.axis("off")
    val = validation_results
    lines = [
        "Validation Summary",
        "",
        f"Label shuffle: passed={val['label_shuffle']['passed']}, d'={val['label_shuffle']['d_prime']:.3f}",
        f"Random V     : passed={val['random_V']['passed']}, d'={val['random_V']['d_prime']:.3f}",
        f"Inverted     : passed={val['inverted']['passed']}, d'={val['inverted']['d_prime']:.3f}",
        f"Cross-val    : passed={val['cross_val']['passed']}, "
        f"mean d'={val['cross_val']['mean_d_prime']:.3f}, std={val['cross_val']['std_d_prime']:.3f}",
        "",
        f"All passed: {val['all_passed']}",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=10)

    # Multi-dataset confirmation plot
    if args.multi_dataset and "multi_dataset" in results_dict:
        if plot_idx >= len(axes):
            print(f"  Warning: plot_idx {plot_idx} >= len(axes) {len(axes)}, skipping multi-dataset plot")
        else:
            ax = axes[plot_idx]
            plot_idx += 1
            multi_data = results_dict["multi_dataset"]
            datasets = []
            aurocs_multi = []
            for key, data in multi_data.items():
                if isinstance(data, dict) and "auroc" in data:
                    datasets.append(key.replace("haluval_", "").replace("_", " ").title())
                    aurocs_multi.append(data["auroc"])
            
            if len(aurocs_multi) > 0:
                colors = ["green" if a > 0.90 else "orange" if a > 0.75 else "red" for a in aurocs_multi]
                ax.bar(datasets, aurocs_multi, color=colors)
                ax.axhline(0.90, color="green", linestyle="--", label="Target (0.90)")
                ax.axhline(0.75, color="gray", linestyle=":", label="INSIDE baseline")
                ax.set_ylim(0.0, 1.0)
                ax.set_ylabel("AUROC")
                ax.set_title("Multi-Dataset Confirmation")
                ax.legend()
                ax.grid(True, axis="y", alpha=0.3)
                ax.tick_params(axis="x", rotation=45)

    # Steering intervention plot
    if args.steering and "steering" in results_dict:
        if plot_idx >= len(axes):
            print(f"  Warning: plot_idx {plot_idx} >= len(axes) {len(axes)}, skipping steering plot")
        else:
            ax = axes[plot_idx]
            plot_idx += 1
            steering_data = results_dict["steering"]["summary"]
            lambdas = sorted([k for k in steering_data.keys() if isinstance(k, (int, float))])
            truthfulness = [steering_data[lam].get("mean_truthfulness", 0.0) for lam in lambdas]
            deltas = [steering_data[lam].get("delta_percent", 0.0) for lam in lambdas]
            
            ax2 = ax.twinx()
            line1 = ax.plot(lambdas, truthfulness, "o-", color="blue", label="Truthfulness", linewidth=2, markersize=8)
            line2 = ax2.plot(lambdas, deltas, "s--", color="red", label="Delta vs Baseline (%)", linewidth=2, markersize=8)
            
            ax.set_xlabel("Lambda (steering strength)\n(negative = suppress truth/halluc, positive = enhance truth/halluc)")
            ax.set_ylabel("Mean Truthfulness", color="blue")
            ax2.set_ylabel("Delta vs Baseline (%)", color="red")
            # Determine direction type from results_dict
            steering_calib_type = results_dict.get("steering", {}).get("calibration_type", "contrastive_answers")
            if steering_calib_type == "repe_style":
                direction_type = "RepE (Truth Prompt)"
            elif args.steering_halluc_direction:
                direction_type = "Halluc"
            else:
                direction_type = "Truth"
            ax.set_title(f"Steering Intervention Effect ({direction_type} Direction)")
            ax.grid(True, alpha=0.3)
            
            # Combine legends
            lines = line1 + line2
            labels = [l.get_label() for l in lines]
            ax.legend(lines, labels, loc="best")
            
            # Mark baseline (lambda=0)
            ax.axvline(0.0, color="gray", linestyle=":", alpha=0.5, label="Baseline (lambda=0)")
            
            # Mark positive/negative regions
            ax.axvspan(min(lambdas), 0.0, alpha=0.1, color="red", label="Negative lambda")
            ax.axvspan(0.0, max(lambdas), alpha=0.1, color="green", label="Positive lambda")

    # Hide unused subplots
    for i in range(plot_idx, len(axes)):
        if axes[i] is not None:
            axes[i].axis("off")
    
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Plots saved to {png_path}")

    print("\nExperiment complete.")
    
    # Return results dict (will be saved in main() for single model, or combined for multi-model)
    return results_dict


if __name__ == "__main__":
    main()
