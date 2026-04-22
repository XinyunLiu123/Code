#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTDC (Hesitation-Triggered Differential Calibration) — Discriminative Mode for Qwen-VL
Designed for polling tasks like POPE / MME (Yes/No or multiple choice).

Adapts to Qwen2-VL / Qwen2.5-VL / Qwen3-VL architectures.
Includes OOM prevention mechanisms, tensor isolation, and native SDPA acceleration.
"""

import argparse
import json
import math
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import shortuuid

from transformers import AutoProcessor, AutoModelForVision2Seq

# ─────────────────────────────────────────────
# Utility Functions
# ─────────────────────────────────────────────

def split_list(lst, n: int):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i: i + chunk_size] for i in range(0, len(lst), chunk_size)]

def get_chunk(lst, n: int, k: int):
    return split_list(lst, n)[k]

def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = a.float()
    b = b.float()
    denom = (a.norm(p=2) * b.norm(p=2)).clamp_min(eps)
    return torch.dot(a, b) / denom

def _get_lm_head_and_norm(model):
    """Adapts to Qwen architecture (handles model.lm_head and model.model.norm)"""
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
    hidden_last: torch.Tensor,
    lm_head: torch.nn.Module,
    final_norm: Optional[torch.nn.Module],
    topk_ids: torch.Tensor,
) -> torch.Tensor:
    h = hidden_last
    if final_norm is not None:
        h = final_norm(h)
    W = getattr(lm_head, "weight", None)
    if W is None:
        full = lm_head(h)
        return full.index_select(dim=-1, index=topk_ids)
    h = h.to(dtype=W.dtype)
    Wk = W.index_select(dim=0, index=topk_ids)
    logits_k = h @ Wk.t()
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
    cand_ids: Dict[str, List[int]] = {}
    for c in candidates:
        variants = {c, c.lower(), c.upper(), c.capitalize(),
                    " " + c, " " + c.lower(), " " + c.upper(), " " + c.capitalize()}
        ids = []
        for v in variants:
            enc = tokenizer.encode(v, add_special_tokens=False)
            if len(enc) == 1:
                tok_id = enc[0]
                if tok_id not in ids:
                    ids.append(tok_id)
        if not ids:
            enc = tokenizer.encode(c, add_special_tokens=False)
            ids = [enc[0]] if enc else []
        cand_ids[c] = ids
    return cand_ids

def _candidate_score(
    logits: torch.Tensor,
    token_ids: List[int],
    agg: str = "logsumexp",
) -> float:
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
# Hesitation Computation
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
    k = max(2, int(topk))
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
    spike = (s_tensor > 0.5).float().mean()
    hes = spike + core
    return float(hes.item()), float(core.item()), float(spike.item())

# ─────────────────────────────────────────────
# Qwen-VL Forward Pass
# ─────────────────────────────────────────────

@torch.inference_mode()
def _forward_branch(
    model,
    inputs: Dict[str, torch.Tensor],
    need_hidden: bool = False,
) -> Tuple[torch.Tensor, Optional[Tuple]]:
    out = model(
        **inputs,
        use_cache=False,
        output_hidden_states=need_hidden,
        return_dict=True,
    )
    logits = out.logits[:, -1, :]
    hs = out.hidden_states if need_hidden else None
    return logits, hs

# ─────────────────────────────────────────────
# HTDC Core Logic
# ─────────────────────────────────────────────

@torch.inference_mode()
def htdc_discriminative_score(
    *,
    model,
    inputs_full: Dict[str, torch.Tensor],
    inputs_x0: Dict[str, torch.Tensor],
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
    cand_token_ids_flat = []
    for ids in cand_token_ids.values():
        cand_token_ids_flat.extend(ids)
    cand_token_ids_flat = list(set(cand_token_ids_flat))

    # Step 1: Full branch
    logits_full, hidden_states = _forward_branch(model, inputs_full, need_hidden=True)
    s_full = {c: _candidate_score(logits_full, cand_token_ids[c], htdc_score_agg) for c in candidates}
    winner_full = max(s_full, key=lambda c: s_full[c])

    # Step 2: Hesitation Computation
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
        "hes": hes, "core": core, "spike": spike, "w": w,
        "triggered": False, "winner_full": winner_full, "winner_cal": winner_full, "s_full": s_full,
    }

    if w <= float(htdc_w_min):
        return winner_full, stats

    stats["triggered"] = True

    # Step 3: V0 probe (with tensor cloning isolation)
    if htdc_v0_scale > 0.0 and htdc_lambda_v != 0.0 and "pixel_values" in inputs_full:
        logits_v0_acc = torch.zeros_like(logits_full)
        n_samples = max(1, int(htdc_v0_samples))
        for _ in range(n_samples):
            noisy_inputs = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs_full.items()}
            noise = torch.randn_like(noisy_inputs["pixel_values"]) * float(htdc_v0_scale)
            noisy_inputs["pixel_values"] += noise
            
            logits_v0_i, _ = _forward_branch(model, noisy_inputs, need_hidden=False)
            logits_v0_acc += logits_v0_i
            
        logits_v0 = logits_v0_acc / n_samples
        s_v0 = {c: _candidate_score(logits_v0, cand_token_ids[c], htdc_score_agg) for c in candidates}
    else:
        s_v0 = {c: s_full[c] for c in candidates}

    # Step 4: X0 probe
    if htdc_lambda_x != 0.0:
        logits_x0, _ = _forward_branch(model, inputs_x0, need_hidden=False)
        s_x0 = {c: _candidate_score(logits_x0, cand_token_ids[c], htdc_score_agg) for c in candidates}
    else:
        s_x0 = {c: s_full[c] for c in candidates}

    s_cal = {}
    for c in candidates:
        dv = s_full[c] - s_v0[c]
        dx = s_full[c] - s_x0[c]
        s_cal[c] = s_full[c] + w * (float(htdc_lambda_v) * dv + float(htdc_lambda_x) * dx)

    winner_cal = max(s_cal, key=lambda c: s_cal[c])

    if winner_cal != winner_full:
        gain = s_cal[winner_cal] - s_cal[winner_full]
        if gain < float(htdc_eps):
            winner_cal = winner_full

    stats.update({"winner_cal": winner_cal, "s_v0": s_v0, "s_x0": s_x0, "s_cal": s_cal})
    return winner_cal, stats

# ─────────────────────────────────────────────
# Qwen-VL Prompt Construction
# ─────────────────────────────────────────────

def _build_qwen_inputs(processor, image: Image.Image, text: str, device: torch.device, max_pixels: int):
    # OOM Prevention 1: Intercept overly large images and scale them down
    MAX_EDGE = 1024 
    if max(image.size) > MAX_EDGE:
        ratio = MAX_EDGE / max(image.size)
        new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": text}
        ]}
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    processor_kwargs = {
        "text": [text_prompt],
        "images": [image],
        "return_tensors": "pt",
        "padding": True
    }
    
    # OOM Prevention 2: Limit visual tokens via processor
    if max_pixels is not None:
        processor_kwargs["max_pixels"] = max_pixels
        
    inputs = processor(**processor_kwargs)
    return {k: v.to(device) for k, v in inputs.items()}

# ─────────────────────────────────────────────
# Main Evaluation Loop
# ─────────────────────────────────────────────

def eval_model(args):
    device = torch.device(args.device)

    print("[INFO] Loading Qwen-VL processor and model...")
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model_path, 
        dtype=torch.bfloat16, 
        device_map=args.device_map or "auto",
        attn_implementation="sdpa"
    )
    model.eval()
    tokenizer = processor.tokenizer

    candidates = [c.strip() for c in args.candidates.split(",")]
    cand_token_ids = _resolve_candidate_token_ids(tokenizer, candidates)
    print(f"[INFO] Candidates: {candidates}")

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)

    gstat = {"n": 0, "triggered": 0, "hes_sum": 0.0, "w_sum": 0.0}

    with open(answers_file, "w") as ans_file:
        for line in tqdm(questions):
            gstat["n"] += 1
            qid = line["question_id"]
            image_file = line["image"]
            qs = line["text"]

            image = Image.open(os.path.join(args.image_folder, image_file)).convert("RGB")
            
            inputs_full = _build_qwen_inputs(processor, image, qs, device, args.max_pixels)
            inputs_x0 = _build_qwen_inputs(processor, image, args.htdc_x0_template, device, args.max_pixels)

            pred, stats = htdc_discriminative_score(
                model=model,
                inputs_full=inputs_full,
                inputs_x0=inputs_x0,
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
                s_full_str = " | ".join(f"{c}:{stats['s_full'][c]:.3f}" for c in candidates)
                s_cal_str = " | ".join(f"{c}:{stats['s_cal'][c]:.3f}" for c in candidates) if "s_cal" in stats else ""
                
                tqdm.write(
                    f"[DEBUG] n={gstat['n']} triggered={stats['triggered']} avg_trigger_rate={avg_tr:.3f} "
                    f"hes={stats['hes']:.4f} w={stats['w']:.4f} avg_hes={avg_hes:.4f} avg_w={avg_w:.4f}\n"
                    f"       s_full=[{s_full_str}]  winner_full={stats['winner_full']}\n"
                    f"       s_cal=[{s_cal_str}]  winner_cal={stats['winner_cal']}"
                )

            ans_file.write(json.dumps({
                "question_id": qid,
                "prompt": qs,
                "text": pred,
                "answer_id": shortuuid.uuid(),
                "model_id": args.model_path.split("/")[-1],
                "metadata": {
                    "method": "htdc_disc",
                    "triggered": stats["triggered"],
                    "hes": round(stats["hes"], 5),
                    "w": round(stats["w"], 5),
                    "winner_full": stats["winner_full"],
                    "winner_cal": stats["winner_cal"],
                },
            }) + "\n")
            ans_file.flush()

    if gstat["n"] > 0:
        print(f"\n[Done] total={gstat['n']} trigger_rate={gstat['triggered'] / gstat['n']:.3f} "
              f"avg_hes={gstat['hes_sum'] / gstat['n']:.4f} avg_w={gstat['w_sum'] / gstat['n']:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTDC Discriminative Scoring for Qwen-VL")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-map", type=str, default=None)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="Limit max pixels for Qwen visual inputs (OOM prevention)")
    parser.add_argument("--debug-every", type=int, default=0)
    parser.add_argument("--candidates", type=str, default="Yes,No")
    parser.add_argument("--htdc_score_agg", type=str, default="logsumexp", choices=["logsumexp", "max"])
    parser.add_argument("--htdc_x0_template", type=str, default="Based on the image, answer briefly.")
    parser.add_argument("--htdc_topk", type=int, default=32)
    parser.add_argument("--htdc_tau_kw", type=float, default=1.0)
    parser.add_argument("--htdc_momentum", type=float, default=0.9)
    parser.add_argument("--htdc_layers_k", type=int, default=8)
    parser.add_argument("--htdc_layer_stride", type=int, default=1)
    parser.add_argument("--htdc_delta", type=float, default=0.45)
    parser.add_argument("--htdc_T_hes", type=float, default=0.10)
    parser.add_argument("--htdc_w_min", type=float, default=0.40)
    parser.add_argument("--htdc_v0_scale", type=float, default=0.8)
    parser.add_argument("--htdc_v0_samples", type=int, default=1)
    parser.add_argument("--htdc_lambda_v", type=float, default=1.5)
    parser.add_argument("--htdc_lambda_x", type=float, default=1.0)
    parser.add_argument("--htdc_eps", type=float, default=0.0)
    args = parser.parse_args()
    eval_model(args)