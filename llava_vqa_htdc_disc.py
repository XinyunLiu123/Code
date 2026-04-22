#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTDC (Hesitation-Triggered Differential Calibration) — Discriminative Mode
Designed for discriminative benchmarks like POPE / MME (Yes/No or multiple choice).

Core Logic (Eq. 3-14):
  - Candidate Scoring: Aggregate log-probs for each candidate c using LogSumExp.
  - Hesitation Detection: Compute layer-wise hesitation from the full-branch hidden states of the prompt.
  - Triggering: If triggered, run V0 (visual-nullification) and X0 (semantic-nullification) probes.
  - Differential Calibration: s'(c) = s_full(c) + w * (λv * dv(c) + λx * dx(c))
  - Hysteresis Margin: Retain original prediction if calibration gain < ε.

Key differences from the generative script:
  - Evaluates only the "first meaningful token" rather than auto-regressive generation.
  - Hesitation is computed using the hidden states at the last position of the prompt.
  - V0 applies independent Gaussian noise per sample and supports averaging (--htdc_v0_samples).
"""

import argparse
import inspect
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import shortuuid

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    tokenizer_image_token,
    process_images,
    get_model_name_from_path,
)


# ─────────────────────────────────────────────
# Utility Functions
# ─────────────────────────────────────────────

def split_list(lst, n: int):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i: i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n: int, k: int):
    return split_list(lst, n)[k]


def _get_stop_str(conv) -> str:
    if getattr(conv, "sep_style", None) == SeparatorStyle.TWO:
        return conv.sep2
    return conv.sep


def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Returns scalar cosine similarity between a and b [K]"""
    a = a.float()
    b = b.float()
    denom = (a.norm(p=2) * b.norm(p=2)).clamp_min(eps)
    return torch.dot(a, b) / denom


def _get_lm_head_and_norm(model):
    """Returns (lm_head, final_norm_or_None) for LLaVA-LLaMA architecture."""
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
    final_norm = None
    backbone = getattr(model, "model", None)
    if backbone is not None and hasattr(backbone, "norm"):
        final_norm = backbone.norm
    elif hasattr(model, "norm"):
        final_norm = model.norm
    return lm_head, final_norm


def _project_to_topk_logits(
    *,
    hidden_last: torch.Tensor,        # [1, hidden]
    lm_head: torch.nn.Module,
    final_norm: Optional[torch.nn.Module],
    topk_ids: torch.Tensor,           # [K] long
) -> torch.Tensor:
    """Efficiently compute logits only on Top-K tokens, returning [1, K]"""
    h = hidden_last
    if final_norm is not None:
        h = final_norm(h)
    W = getattr(lm_head, "weight", None)
    if W is None:
        full = lm_head(h)
        return full.index_select(dim=-1, index=topk_ids)
    h = h.to(dtype=W.dtype)
    Wk = W.index_select(dim=0, index=topk_ids)    # [K, hidden]
    logits_k = h @ Wk.t()                         # [1, K]
    bias = getattr(lm_head, "bias", None)
    if bias is not None:
        logits_k = logits_k + bias.index_select(dim=0, index=topk_ids)
    return logits_k


# ─────────────────────────────────────────────
# Candidate Token ID Resolution
# ─────────────────────────────────────────────

def _resolve_candidate_token_ids(
    tokenizer, candidates: List[str]
) -> Dict[str, List[int]]:
    """
    Maps candidate strings to token id lists (including case/space variants).
    e.g., "yes" -> [id("yes"), id("Yes"), id(" yes"), id(" Yes")]
    """
    cand_ids: Dict[str, List[int]] = {}
    for c in candidates:
        variants = {c, c.lower(), c.upper(), c.capitalize(),
                    " " + c, " " + c.lower(), " " + c.upper(), " " + c.capitalize()}
        ids = []
        for v in variants:
            enc = tokenizer.encode(v, add_special_tokens=False)
            # Only keep single-token variants for simplicity
            if len(enc) == 1:
                tok_id = enc[0]
                if tok_id not in ids:
                    ids.append(tok_id)
        if not ids:
            # Fallback: force take the first token
            enc = tokenizer.encode(c, add_special_tokens=False)
            ids = [enc[0]] if enc else []
        cand_ids[c] = ids
    return cand_ids


def _candidate_score(
    logits: torch.Tensor,          # [1, vocab] or [vocab]
    token_ids: List[int],
    agg: str = "logsumexp",
) -> float:
    """
    Aggregates log-probs for all token variants of a candidate. (Eq. 3)
    agg: "logsumexp" (default) or "max"
    """
    if logits.dim() == 2:
        logits = logits[0]           
    logp = F.log_softmax(logits.float(), dim=-1)
    ids_t = torch.tensor(token_ids, dtype=torch.long, device=logits.device)
    vals = logp.index_select(0, ids_t)
    if agg == "logsumexp":
        return float(torch.logsumexp(vals, dim=0).item())
    else:
        return float(vals.max().item())


# ─────────────────────────────────────────────
# Hesitation Computation (Eq. 4-10)
# ─────────────────────────────────────────────

def compute_hesitation(
    *,
    model,
    full_logits: torch.Tensor,               
    full_hidden_states: Tuple[torch.Tensor, ...], 
    cand_token_ids_flat: List[int],          
    topk: int,
    tau_kw: float,
    momentum: float,
    layers_k: int,
    layer_stride: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Returns (hes, core, spike).
    Calculates hesitation using the hidden states at the final prompt position.
    """
    k = max(2, int(topk))
    # K_t = TopK(z_t, k) U candidate token ids (Eq. 5)
    topk_from_logits = torch.topk(full_logits, k=k, dim=-1).indices[0]  
    if cand_token_ids_flat:
        cand_t = torch.tensor(cand_token_ids_flat, dtype=torch.long, device=device)
        topk_ids = torch.unique(torch.cat([topk_from_logits, cand_t]))
    else:
        topk_ids = topk_from_logits

    lm_head, final_norm = _get_lm_head_and_norm(model)

    hs = full_hidden_states
    num_layers = len(hs) - 1   
    if num_layers <= 1:
        return 0.0, 0.0, 0.0

    lk = max(2, int(layers_k))
    stride = max(1, int(layer_stride))
    start_layer = max(1, num_layers - lk + 1)
    sampled = list(range(start_layer, num_layers + 1, stride))
    if len(sampled) < 2:
        sampled = list(range(max(1, num_layers - 1), num_layers + 1))

    # Compute restricted distribution on K_t per sampled layer (Eq. 6)
    q_list: List[torch.Tensor] = []
    for li in sampled:
        h_last = hs[li][:, -1, :]   
        logits_k = _project_to_topk_logits(
            hidden_last=h_last,
            lm_head=lm_head,
            final_norm=final_norm,
            topk_ids=topk_ids,
        )  
        q = F.softmax(logits_k / float(tau_kw), dim=-1)[0]  
        q_list.append(q)

    # Compute layer-wise hesitation (Eq. 7-9)
    s_list: List[torch.Tensor] = []
    prev_mom = torch.zeros_like(q_list[0])
    for i in range(1, len(q_list)):
        dq = q_list[i] - q_list[i - 1]                           
        mom = momentum * prev_mom + (1.0 - momentum) * dq        
        cos = _safe_cosine(dq, mom)
        s = 1.0 - cos                                            
        s_list.append(s)
        prev_mom = mom.detach()

    if not s_list:
        return 0.0, 0.0, 0.0

    s_tensor = torch.stack([x.to(device) for x in s_list])
    core = s_tensor.mean()
    # Spike ratio (approximated by thresholding)
    spike = (s_tensor > 0.5).float().mean()
    hes = spike + core
    return float(hes.item()), float(core.item()), float(spike.item())


# ─────────────────────────────────────────────
# Single Forward Pass
# ─────────────────────────────────────────────

@torch.inference_mode()
def _forward_branch(
    model,
    input_ids: torch.Tensor,       
    images: torch.Tensor,          
    image_sizes: List,
    need_hidden: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple]]:
    """Returns (last_token_logits, hidden_states_or_None)"""
    out = model(
        input_ids=input_ids,
        images=images,
        image_sizes=image_sizes,
        use_cache=False,
        output_hidden_states=need_hidden,
        return_dict=True,
    )
    logits = out.logits[:, -1, :]  
    hs = out.hidden_states if need_hidden else None
    return logits, hs


# ─────────────────────────────────────────────
# HTDC Candidate Scoring (Core Logic)
# ─────────────────────────────────────────────

@torch.inference_mode()
def htdc_discriminative_score(
    *,
    model,
    tokenizer,
    prompt_ids_full: torch.Tensor,    
    prompt_ids_x0: torch.Tensor,      
    images_full: torch.Tensor,        
    image_sizes: List,
    candidates: List[str],            
    cand_token_ids: Dict[str, List[int]],
    htdc_topk: int,
    htdc_tau_kw: float,
    htdc_momentum: float,
    htdc_delta: float,
    htdc_T_hes: float,
    htdc_w_min: float,
    htdc_lambda_v: float,
    htdc_lambda_x: float,
    htdc_eps: float,
    htdc_layers_k: int,
    htdc_layer_stride: int,
    htdc_v0_scale: float,
    htdc_v0_samples: int,
    htdc_score_agg: str,
    device: torch.device,
) -> Tuple[str, Dict]:
    """
    Performs HTDC candidate scoring for a single query.
    """
    cand_token_ids_flat = []
    for ids in cand_token_ids.values():
        cand_token_ids_flat.extend(ids)
    cand_token_ids_flat = list(set(cand_token_ids_flat))

    # --- Step 1: Full branch inference ---
    logits_full, hidden_states = _forward_branch(
        model, prompt_ids_full, images_full, image_sizes, need_hidden=True
    )

    s_full = {
        c: _candidate_score(logits_full, cand_token_ids[c], htdc_score_agg)
        for c in candidates
    }
    winner_full = max(s_full, key=lambda c: s_full[c])

    # --- Step 2: Compute hesitation and soft gate ---
    hes, core, spike = compute_hesitation(
        model=model,
        full_logits=logits_full,
        full_hidden_states=hidden_states,
        cand_token_ids_flat=cand_token_ids_flat,
        topk=htdc_topk,
        tau_kw=htdc_tau_kw,
        momentum=htdc_momentum,
        layers_k=htdc_layers_k,
        layer_stride=htdc_layer_stride,
        device=device,
    )

    w_raw = (hes - float(htdc_delta)) / max(float(htdc_T_hes), 1e-6)
    w = float(torch.sigmoid(torch.tensor(w_raw)).item())

    stats = {
        "hes": hes,
        "core": core,
        "spike": spike,
        "w": w,
        "triggered": False,
        "winner_full": winner_full,
        "winner_cal": winner_full,
        "s_full": s_full,
    }

    # --- Step 3: Exit early if not triggered ---
    if w <= float(htdc_w_min):
        return winner_full, stats

    # --- Step 4: Run V0 and X0 probes ---
    stats["triggered"] = True

    if htdc_v0_scale > 0.0 and htdc_lambda_v != 0.0:
        logits_v0_acc = torch.zeros_like(logits_full)
        n_samples = max(1, int(htdc_v0_samples))
        for _ in range(n_samples):
            noise = torch.randn_like(images_full) * float(htdc_v0_scale)
            images_v0 = images_full + noise
            logits_v0_i, _ = _forward_branch(
                model, prompt_ids_full, images_v0, image_sizes, need_hidden=False
            )
            logits_v0_acc += logits_v0_i
        logits_v0 = logits_v0_acc / n_samples
        s_v0 = {
            c: _candidate_score(logits_v0, cand_token_ids[c], htdc_score_agg)
            for c in candidates
        }
    else:
        s_v0 = {c: s_full[c] for c in candidates}

    if htdc_lambda_x != 0.0:
        logits_x0, _ = _forward_branch(
            model, prompt_ids_x0, images_full, image_sizes, need_hidden=False
        )
        s_x0 = {
            c: _candidate_score(logits_x0, cand_token_ids[c], htdc_score_agg)
            for c in candidates
        }
    else:
        s_x0 = {c: s_full[c] for c in candidates}

    # Differential Calibration
    s_cal = {}
    for c in candidates:
        dv = s_full[c] - s_v0[c]
        dx = s_full[c] - s_x0[c]
        s_cal[c] = s_full[c] + w * (
            float(htdc_lambda_v) * dv + float(htdc_lambda_x) * dx
        )

    winner_cal = max(s_cal, key=lambda c: s_cal[c])

    # --- Step 5: Hysteresis margin ---
    if winner_cal != winner_full:
        gain = s_cal[winner_cal] - s_cal[winner_full]
        if gain < float(htdc_eps):
            winner_cal = winner_full

    stats["winner_cal"] = winner_cal
    stats["s_v0"] = s_v0
    stats["s_x0"] = s_x0
    stats["s_cal"] = s_cal

    return winner_cal, stats


# ─────────────────────────────────────────────
# Prompt Construction
# ─────────────────────────────────────────────

def _build_prompt_ids(
    tokenizer,
    conv_mode: str,
    question_text: str,
    mm_use_im_start_end: bool,
) -> Tuple[torch.Tensor, str]:
    if mm_use_im_start_end:
        qs = (DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN
              + DEFAULT_IM_END_TOKEN + "\n" + question_text)
    else:
        qs = DEFAULT_IMAGE_TOKEN + "\n" + question_text

    conv = conv_templates[conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    stop_str = _get_stop_str(conv)

    input_ids = tokenizer_image_token(
        prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
    ).unsqueeze(0)
    return input_ids, stop_str


# ─────────────────────────────────────────────
# Main Evaluation Loop
# ─────────────────────────────────────────────

def eval_model(args):
    disable_torch_init()
    device = torch.device(args.device)

    model_path = os.path.expanduser(args.model_path)
    model_name = get_model_name_from_path(model_path)

    lpm_kwargs = {}
    try:
        sig = inspect.signature(load_pretrained_model)
        if "device_map" in sig.parameters:
            dm = args.device_map
            if dm in (None, "", "none", "None"):
                dm = None
            lpm_kwargs["device_map"] = dm
    except Exception:
        pass

    tokenizer, model, image_processor, _ctx_len = load_pretrained_model(
        model_path, args.model_base, model_name, **lpm_kwargs
    )
    model.eval()

    if getattr(args, "device_map", None) in (None, "", "none", "None"):
        model.to(device)
        try:
            if hasattr(model, "get_vision_tower"):
                vt = model.get_vision_tower()
                if isinstance(vt, (list, tuple)) and len(vt) > 0:
                    vt = vt[0]
                if hasattr(vt, "to"):
                    vt.to(device)
        except Exception:
            pass

    # Parse candidates
    candidates = [c.strip() for c in args.candidates.split(",")]
    cand_token_ids = _resolve_candidate_token_ids(tokenizer, candidates)
    print(f"[INFO] Candidates: {candidates}")
    for c, ids in cand_token_ids.items():
        tok_strs = [tokenizer.decode([i]) for i in ids]
        print(f"  '{c}' -> token ids {ids} ({tok_strs})")

    x0_template = args.htdc_x0_template
    mm_use_im_start_end = bool(getattr(model.config, "mm_use_im_start_end", False))

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)

    gstat = {
        "n": 0,
        "triggered": 0,
        "hes_sum": 0.0,
        "w_sum": 0.0,
    }

    with open(answers_file, "w") as ans_file:
        for line in tqdm(questions):
            gstat["n"] += 1
            qid = line["question_id"]
            image_file = line["image"]
            qs = line["text"]

            prompt_ids_full, stop_str = _build_prompt_ids(
                tokenizer, args.conv_mode, qs, mm_use_im_start_end
            )
            prompt_ids_x0, _ = _build_prompt_ids(
                tokenizer, args.conv_mode, x0_template, mm_use_im_start_end
            )
            prompt_ids_full = prompt_ids_full.to(device)
            prompt_ids_x0 = prompt_ids_x0.to(device)

            image = Image.open(
                os.path.join(args.image_folder, image_file)
            ).convert("RGB")
            image_tensor = process_images([image], image_processor, model.config)[0]
            image_tensor = image_tensor.to(device=device, dtype=torch.float16).unsqueeze(0)

            pred, stats = htdc_discriminative_score(
                model=model,
                tokenizer=tokenizer,
                prompt_ids_full=prompt_ids_full,
                prompt_ids_x0=prompt_ids_x0,
                images_full=image_tensor,
                image_sizes=[image.size],
                candidates=candidates,
                cand_token_ids=cand_token_ids,
                htdc_topk=args.htdc_topk,
                htdc_tau_kw=args.htdc_tau_kw,
                htdc_momentum=args.htdc_momentum,
                htdc_delta=args.htdc_delta,
                htdc_T_hes=args.htdc_T_hes,
                htdc_w_min=args.htdc_w_min,
                htdc_lambda_v=args.htdc_lambda_v,
                htdc_lambda_x=args.htdc_lambda_x,
                htdc_eps=args.htdc_eps,
                htdc_layers_k=args.htdc_layers_k,
                htdc_layer_stride=args.htdc_layer_stride,
                htdc_v0_scale=args.htdc_v0_scale,
                htdc_v0_samples=args.htdc_v0_samples,
                htdc_score_agg=args.htdc_score_agg,
                device=device,
            )

            gstat["triggered"] += int(stats["triggered"])
            gstat["hes_sum"] += stats["hes"]
            gstat["w_sum"] += stats["w"]

            if args.debug_every > 0 and gstat["n"] % args.debug_every == 0:
                avg_tr = gstat["triggered"] / gstat["n"]
                avg_hes = gstat["hes_sum"] / gstat["n"]
                avg_w = gstat["w_sum"] / gstat["n"]
                s_full_str = " | ".join(
                    f"{c}:{stats['s_full'][c]:.3f}" for c in candidates
                )
                s_cal_str = ""
                if "s_cal" in stats:
                    s_cal_str = " | ".join(
                        f"{c}:{stats['s_cal'][c]:.3f}" for c in candidates
                    )
                print(
                    f"\n[DEBUG] n={gstat['n']} "
                    f"triggered={stats['triggered']} "
                    f"avg_trigger_rate={avg_tr:.3f} "
                    f"hes={stats['hes']:.4f} "
                    f"w={stats['w']:.4f} "
                    f"avg_hes={avg_hes:.4f} "
                    f"avg_w={avg_w:.4f}\n"
                    f"       s_full=[{s_full_str}]  winner_full={stats['winner_full']}\n"
                    f"       s_cal=[{s_cal_str}]  winner_cal={stats['winner_cal']}"
                )

            ans_id = shortuuid.uuid()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "prompt": qs,
                        "text": pred,
                        "answer_id": ans_id,
                        "model_id": model_name,
                        "metadata": {
                            "method": "htdc_disc",
                            "triggered": stats["triggered"],
                            "hes": round(stats["hes"], 5),
                            "w": round(stats["w"], 5),
                            "winner_full": stats["winner_full"],
                            "winner_cal": stats["winner_cal"],
                            "htdc_delta": args.htdc_delta,
                            "htdc_w_min": args.htdc_w_min,
                            "htdc_lambda_v": args.htdc_lambda_v,
                            "htdc_lambda_x": args.htdc_lambda_x,
                            "htdc_v0_scale": args.htdc_v0_scale,
                        },
                    }
                )
                + "\n"
            )
            ans_file.flush()

    if gstat["n"] > 0:
        print(
            f"\n[Done] total={gstat['n']} "
            f"trigger_rate={gstat['triggered'] / gstat['n']:.3f} "
            f"avg_hes={gstat['hes_sum'] / gstat['n']:.4f} "
            f"avg_w={gstat['w_sum'] / gstat['n']:.4f}"
        )


# ─────────────────────────────────────────────
# Argument Parsing
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HTDC discriminative scoring for POPE / MME"
    )

    # -- Base Configurations --
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-map", dest="device_map", type=str, default=None)
    parser.add_argument("--debug-every", type=int, default=0,
                        help="Print debug info every N samples (0=off)")

    # -- Candidate Settings --
    parser.add_argument(
        "--candidates", type=str, default="Yes,No",
        help="Comma-separated list of candidate answers, e.g., 'Yes,No' or 'A,B,C,D'"
    )
    parser.add_argument(
        "--htdc_score_agg", type=str, default="logsumexp",
        choices=["logsumexp", "max"],
        help="Aggregation method for candidate token variants (Eq. 3)"
    )

    # -- X0 Semantic Nullification Template --
    parser.add_argument(
        "--htdc_x0_template", type=str,
        default="Based on the image, answer briefly.",
        help="Template for the X0 probe (preserves format, strips semantics)"
    )

    # -- Hesitation Detection Hyperparameters --
    parser.add_argument("--htdc_topk", type=int, default=32,
                        help="Number of top logits used for K_t formulation (Eq. 5)")
    parser.add_argument("--htdc_tau_kw", type=float, default=1.0,
                        help="Temperature for keyword distribution (Eq. 6)")
    parser.add_argument("--htdc_momentum", type=float, default=0.9,
                        help="EMA momentum coefficient α (Eq. 8)")
    parser.add_argument("--htdc_layers_k", type=int, default=8,
                        help="Number of late layers sampled for hesitation computation")
    parser.add_argument("--htdc_layer_stride", type=int, default=1,
                        help="Stride for layer sampling (e.g., 2 = skip every other layer)")

    # -- Trigger Gating Hyperparameters --
    parser.add_argument("--htdc_delta", type=float, default=0.45,
                        help="Sigmoid gate center (Eq. 10)")
    parser.add_argument("--htdc_T_hes", type=float, default=0.10,
                        help="Sigmoid gate temperature (Eq. 10)")
    parser.add_argument("--htdc_w_min", type=float, default=0.40,
                        help="Minimum gate weight to trigger calibration")

    # -- V0 Visual Perturbation Hyperparameters --
    parser.add_argument("--htdc_v0_scale", type=float, default=0.8,
                        help="Standard deviation of Gaussian noise for V0 probe (Eq. 11)")
    parser.add_argument("--htdc_v0_samples", type=int, default=1,
                        help="Number of noise samples for V0 probe averaging")

    # -- Differential Calibration Hyperparameters --
    parser.add_argument("--htdc_lambda_v", type=float, default=1.5,
                        help="Weight for the visual differential term λv (Eq. 14)")
    parser.add_argument("--htdc_lambda_x", type=float, default=1.0,
                        help="Weight for the semantic differential term λx (Eq. 14)")
    parser.add_argument("--htdc_eps", type=float, default=0.0,
                        help="Hysteresis margin: retain original prediction if gain < eps")

    args = parser.parse_args()
    eval_model(args)