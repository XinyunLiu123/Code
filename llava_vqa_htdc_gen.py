#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTDC (Hesitation-Triggered Differential Calibration) — Generative Mode
Designed for open-ended image captioning and reasoning evaluation (e.g., CHAIR, MM-Vet).

HTDC adapted to open-ended generation:
- Full branch: Baseline prompt.
- Hesitation (per decoding step): Computed from intermediate-layer keyword distributions on Top-K tokens.
- Trigger: When hesitation is high, run two probe branches:
    V0: Visual-nullification (injects Gaussian Noise)
    X0: Semantic-nullification (replaces question text with a format-only template)
- Differential calibration on logits:
    z' = z_full + w * (λv * (z_full - z_v0) + λx * (z_full - z_x0))
- Uses Adaptive Plausibility Constraint (APC) to prevent garbage token generation.

Notes:
- Probes are computed ONLY when triggered, utilizing lazy KV-cache updates to minimize overhead.
"""

import argparse
import inspect
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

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
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path


# ─────────────────────────────────────────────
# Helpers: Chunking & Sampling
# ─────────────────────────────────────────────

def split_list(lst, n: int):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n: int, k: int):
    return split_list(lst, n)[k]


def _top_p_sample(logits_1d: torch.Tensor, top_p: float) -> torch.Tensor:
    """Samples from top-p distribution."""
    if top_p >= 1.0:
        probs = F.softmax(logits_1d, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    sorted_logits, sorted_indices = torch.sort(logits_1d, descending=True)
    sorted_probs = F.softmax(sorted_logits, dim=-1)
    cumprobs = torch.cumsum(sorted_probs, dim=-1)

    cutoff = torch.sum(cumprobs <= top_p).item()
    cutoff = max(cutoff, 1)
    kept_logits = sorted_logits[:cutoff]
    kept_indices = sorted_indices[:cutoff]

    kept_probs = F.softmax(kept_logits, dim=-1)
    sampled_local = torch.multinomial(kept_probs, num_samples=1)
    return kept_indices[sampled_local]


def _get_stop_str(conv) -> str:
    if getattr(conv, "sep_style", None) == SeparatorStyle.TWO:
        return conv.sep2
    return conv.sep


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Returns scalar cosine similarity between a and b [K]"""
    a = a.float()
    b = b.float()
    denom = (a.norm(p=2) * b.norm(p=2)).clamp_min(eps)
    return torch.dot(a, b) / denom


def _get_lm_head_and_norm(model):
    """Returns (lm_head_module, final_norm_module_or_None)."""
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
    hidden_last: torch.Tensor,           # [1, hidden]
    lm_head: torch.nn.Module,
    final_norm: Optional[torch.nn.Module],
    topk_ids: torch.Tensor,              # [K] (long)
) -> torch.Tensor:
    """Efficiently compute logits on Top-K ids only: [1, K]"""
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
# Branch Cache for Lazy Probe Computation
# ─────────────────────────────────────────────

@dataclass
class ProbeCache:
    prompt_ids: torch.Tensor           # [1, prompt_len]
    prompt_len: int
    past_key_values: Any = None
    cached_gen_len: int = 0            # number of generated tokens already incorporated
    last_logits: Optional[torch.Tensor] = None  

    def ensure_prefix(
        self,
        *,
        model,
        images: torch.Tensor,
        image_sizes: List,
        generated_ids: List[int],
        device: torch.device,
    ) -> torch.Tensor:
        """
        Advances the cache to the current prefix (teacher-forced) 
        and returns the next-token distribution.
        """
        gen_len = len(generated_ids)

        if self.past_key_values is None:
            if gen_len > 0:
                gen = torch.tensor([generated_ids], device=device, dtype=torch.long)
                input_ids = torch.cat([self.prompt_ids, gen], dim=1)
            else:
                input_ids = self.prompt_ids

            out = model(
                input_ids=input_ids,
                images=images,
                image_sizes=image_sizes,
                use_cache=True,
                output_hidden_states=False,
                return_dict=True,
            )
            self.past_key_values = out.past_key_values
            self.cached_gen_len = gen_len
            self.last_logits = out.logits[:, -1, :]
            return self.last_logits

        if gen_len > self.cached_gen_len:
            missing = generated_ids[self.cached_gen_len :]
            input_ids = torch.tensor([missing], device=device, dtype=torch.long)
            out = model(
                input_ids=input_ids,
                images=images,
                image_sizes=image_sizes,
                use_cache=True,
                past_key_values=self.past_key_values,
                output_hidden_states=False,
                return_dict=True,
            )
            self.past_key_values = out.past_key_values
            self.cached_gen_len = gen_len
            self.last_logits = out.logits[:, -1, :]
            return self.last_logits

        if self.last_logits is not None:
            return self.last_logits

        if gen_len > 0:
            last = torch.tensor([[generated_ids[-1]]], device=device, dtype=torch.long)
        else:
            last = self.prompt_ids[:, -1:].to(device)
            
        out = model(
            input_ids=last,
            images=images,
            image_sizes=image_sizes,
            use_cache=True,
            past_key_values=self.past_key_values,
            output_hidden_states=False,
            return_dict=True,
        )
        self.past_key_values = out.past_key_values
        self.last_logits = out.logits[:, -1, :]
        return self.last_logits


# ─────────────────────────────────────────────
# HTDC Hesitation and Calibration Logic
# ─────────────────────────────────────────────

def compute_hesitation(
    *,
    model,
    full_logits: torch.Tensor,             
    full_hidden_states: Tuple[torch.Tensor, ...], 
    topk: int,
    tau_kw: float,
    momentum: float,
    spike_th: float,
    late_ratio: float,
    hes_gamma: float,
    layers_k: int,
    layer_stride: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Returns (hes, core, spike) as floats."""
    k = max(2, int(topk))
    topk_ids = torch.topk(full_logits, k=k, dim=-1).indices[0]  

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

    q_list = []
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

    s_list = []
    prev_mom = torch.zeros_like(q_list[0])
    for i in range(1, len(q_list)):
        dq = q_list[i] - q_list[i - 1]
        mom = momentum * prev_mom + (1.0 - momentum) * dq
        cos = _safe_cosine(dq, mom)
        s = 1.0 - cos
        s_list.append(s)
        prev_mom = mom

    if len(s_list) == 0:
        return 0.0, 0.0, 0.0

    lr = float(late_ratio)
    lr = min(max(lr, 0.1), 1.0)
    start = int((1.0 - lr) * len(s_list))
    late = s_list[start:] if start < len(s_list) else s_list

    late_t = torch.stack([x.to(device=device) for x in late])
    core = late_t.mean()
    spike = (late_t > float(spike_th)).float().mean()
    hes = spike + float(hes_gamma) * core
    return float(hes.item()), float(core.item()), float(spike.item())


@torch.inference_mode()
def htdc_generate(
    *,
    model,
    tokenizer,
    prompt_ids_full: torch.Tensor,     
    prompt_ids_x0: torch.Tensor,       
    images_full: torch.Tensor,         
    image_sizes: List,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    htdc_topk: int,
    htdc_tau_kw: float,
    htdc_momentum: float,
    htdc_spike_th: float,
    htdc_late_ratio: float,
    htdc_hes_gamma: float,
    htdc_delta: float,
    htdc_T_hes: float,
    htdc_w_min: float,
    htdc_lambda_v: float,
    htdc_lambda_x: float,
    htdc_eps: float,
    htdc_layers_k: int,
    htdc_layer_stride: int,
    htdc_use_gap_gate: bool,
    htdc_gap_u: float,
    htdc_T_gap: float,
    htdc_v0_scale: float,
    htdc_apc_k: int, 
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Generates the token sequence utilizing HTDC."""
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        eos_id = 2

    if htdc_v0_scale > 0.0:
        noise = torch.randn_like(images_full) * htdc_v0_scale
        images_v0 = images_full + noise
    else:
        images_v0 = images_full

    out_full = model(
        input_ids=prompt_ids_full,
        images=images_full,
        image_sizes=image_sizes,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
    )
    past_full = out_full.past_key_values
    logits_full = out_full.logits[:, -1, :] 
    hidden_states = out_full.hidden_states

    cache_v0 = ProbeCache(prompt_ids=prompt_ids_full, prompt_len=prompt_ids_full.shape[1])
    cache_x0 = ProbeCache(prompt_ids=prompt_ids_x0, prompt_len=prompt_ids_x0.shape[1])

    generated: List[int] = []
    stats = {
        "steps": 0.0,
        "trigger_steps": 0.0,
        "avg_w": 0.0,
        "avg_hes": 0.0,
        "hes_list": [],  
        "triggered_flags": [] 
    }

    for step in range(int(max_new_tokens)):
        stats["steps"] += 1.0

        hes, core, spike = compute_hesitation(
            model=model,
            full_logits=logits_full,
            full_hidden_states=hidden_states,
            topk=htdc_topk,
            tau_kw=htdc_tau_kw,
            momentum=htdc_momentum,
            spike_th=htdc_spike_th,
            late_ratio=htdc_late_ratio,
            hes_gamma=htdc_hes_gamma,
            layers_k=htdc_layers_k,
            layer_stride=htdc_layer_stride,
            device=device,
        )
        stats["avg_hes"] += hes
        stats["hes_list"].append(hes) 

        w = torch.tensor((hes - float(htdc_delta)) / max(float(htdc_T_hes), 1e-6), device=device)
        w = _sigmoid(w).clamp(0, 1)

        if htdc_use_gap_gate:
            top2 = torch.topk(logits_full, k=2, dim=-1).values[0] 
            gap = (top2[0] - top2[1]).float()
            w_gap = _sigmoid((float(htdc_gap_u) - gap) / max(float(htdc_T_gap), 1e-6))
            w = (w * w_gap).clamp(0, 1)

        w_val = float(w.item())
        stats["avg_w"] += w_val

        if temperature is not None and temperature > 0:
            next_full = _top_p_sample((logits_full[0] / float(temperature)), float(top_p))
            next_full_id = int(next_full.item())
        else:
            next_full_id = int(torch.argmax(logits_full, dim=-1).item())

        triggered = w_val > float(htdc_w_min)
        stats["triggered_flags"].append(triggered) 

        if not triggered:
            next_id = next_full_id
        else:
            stats["trigger_steps"] += 1.0

            logits_v0 = cache_v0.ensure_prefix(
                model=model,
                images=images_v0,
                image_sizes=image_sizes,
                generated_ids=generated,
                device=device,
            )
            logits_x0 = cache_x0.ensure_prefix(
                model=model,
                images=images_full,
                image_sizes=image_sizes,
                generated_ids=generated,
                device=device,
            )
            
            # 1. Convert to log_softmax space to eliminate unnormalized logit drift
            logp_full = F.log_softmax(logits_full, dim=-1)
            logp_v0 = F.log_softmax(logits_v0, dim=-1)
            logp_x0 = F.log_softmax(logits_x0, dim=-1)

            # 2. Dual-probe differential calibration in probability space
            z_cal = logp_full + w * (
                float(htdc_lambda_v) * (logp_full - logp_v0)
                + float(htdc_lambda_x) * (logp_full - logp_x0)
            )

            # 3. Adaptive Plausibility Constraint (APC)
            # Mask out highly improbable "garbage tokens" from the full branch
            apc_k = min(int(htdc_apc_k), z_cal.shape[-1])
            topk_vals, _ = torch.topk(logits_full, k=apc_k, dim=-1)
            min_logit = topk_vals[:, -1].unsqueeze(-1)
            apc_mask = logits_full < min_logit
            z_cal[apc_mask] = -float('inf')

            if temperature is not None and temperature > 0:
                next_tok = _top_p_sample((z_cal[0] / float(temperature)), float(top_p))
                next_id = int(next_tok.item())
            else:
                next_cal_id = int(torch.argmax(z_cal, dim=-1).item())
                if next_cal_id != next_full_id:
                    gain = float((z_cal[0, next_cal_id] - z_cal[0, next_full_id]).item())
                    if gain < float(htdc_eps):
                        next_id = next_full_id
                    else:
                        next_id = next_cal_id
                else:
                    next_id = next_cal_id

        generated.append(next_id)

        if next_id == eos_id:
            break

        in_tok = torch.tensor([[next_id]], device=device, dtype=torch.long)
        out_full = model(
            input_ids=in_tok,
            images=images_full,
            image_sizes=image_sizes,
            use_cache=True,
            past_key_values=past_full,
            output_hidden_states=True,
            return_dict=True,
        )
        past_full = out_full.past_key_values
        logits_full = out_full.logits[:, -1, :]
        hidden_states = out_full.hidden_states

        # v0/x0 caches are advanced lazily only when triggered in subsequent steps.

    if stats["steps"] > 0:
        stats["avg_w"] /= stats["steps"]
        stats["avg_hes"] /= stats["steps"]
    stats["trigger_rate"] = (stats["trigger_steps"] / stats["steps"]) if stats["steps"] > 0 else 0.0

    full_seq = torch.cat([prompt_ids_full, torch.tensor([generated], device=device, dtype=torch.long)], dim=1)
    return full_seq, stats


# ─────────────────────────────────────────────
# Main Evaluation Script
# ─────────────────────────────────────────────

def _build_prompt_ids(tokenizer, conv_mode: str, question_text: str, mm_use_im_start_end: bool):
    if mm_use_im_start_end:
        qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + question_text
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

    tokenizer, model, image_processor, _context_len = load_pretrained_model(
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

    questions = [json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    answers_file = os.path.expanduser(args.answers_file)
    os.makedirs(os.path.dirname(answers_file) or ".", exist_ok=True)

    x0_template = args.htdc_x0_template
    global_stat = {"n": 0, "trigger_rate_sum": 0.0}

    with open(answers_file, "w") as ans_file:
        for line in tqdm(questions):
            global_stat["n"] += 1
            qid = line["question_id"]
            image_file = line["image"]
            qs = line["text"]
            cur_prompt = qs

            prompt_ids_full, stop_str = _build_prompt_ids(
                tokenizer, args.conv_mode, qs, bool(getattr(model.config, "mm_use_im_start_end", False))
            )
            prompt_ids_x0, _ = _build_prompt_ids(
                tokenizer, args.conv_mode, x0_template, bool(getattr(model.config, "mm_use_im_start_end", False))
            )
            prompt_ids_full = prompt_ids_full.to(device)
            prompt_ids_x0 = prompt_ids_x0.to(device)

            image = Image.open(os.path.join(args.image_folder, image_file)).convert("RGB")
            image_tensor = process_images([image], image_processor, model.config)[0]
            image_tensor = image_tensor.to(device=device, dtype=torch.float16).unsqueeze(0)

            full_seq, stats = htdc_generate(
                model=model,
                tokenizer=tokenizer,
                prompt_ids_full=prompt_ids_full,
                prompt_ids_x0=prompt_ids_x0,
                images_full=image_tensor,
                image_sizes=[image.size],
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                htdc_topk=args.htdc_topk,
                htdc_tau_kw=args.htdc_tau_kw,
                htdc_momentum=args.htdc_momentum,
                htdc_spike_th=args.htdc_spike_th,
                htdc_late_ratio=args.htdc_late_ratio,
                htdc_hes_gamma=args.htdc_hes_gamma,
                htdc_delta=args.htdc_delta,
                htdc_T_hes=args.htdc_T_hes,
                htdc_w_min=args.htdc_w_min,
                htdc_lambda_v=args.htdc_lambda_v,
                htdc_lambda_x=args.htdc_lambda_x,
                htdc_eps=args.htdc_eps,
                htdc_layers_k=args.htdc_layers_k,
                htdc_layer_stride=args.htdc_layer_stride,
                htdc_use_gap_gate=bool(args.htdc_use_gap_gate),
                htdc_gap_u=args.htdc_gap_u,
                htdc_T_gap=args.htdc_T_gap,
                htdc_v0_scale=args.htdc_v0_scale, 
                htdc_apc_k=args.htdc_apc_k,
                device=device,
            )

            gen_ids = full_seq[0, prompt_ids_full.shape[1] :]
            outputs = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            if stop_str and stop_str in outputs:
                outputs = outputs.split(stop_str)[0].strip()
                
            trigger_rate_current = stats.get("trigger_rate", 0.0)
            global_stat["trigger_rate_sum"] += trigger_rate_current
            
            if args.debug_every > 0 and (global_stat["n"] % int(args.debug_every) == 0):
                avg_tr_so_far = global_stat["trigger_rate_sum"] / global_stat["n"]
                print(
                    f"\n[DEBUG] n={global_stat['n']} "
                    f"cur_trigger_rate={trigger_rate_current:.3f} "
                    f"avg_trigger_rate={avg_tr_so_far:.3f} "
                    f"hes={stats.get('avg_hes', 0.0):.3f} "
                    f"w_avg={stats.get('avg_w', 0.0):.3f}"
                )

            ans_id = shortuuid.uuid()
            ans_file.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "prompt": cur_prompt,
                        "text": outputs,
                        "answer_id": ans_id,
                        "model_id": model_name,
                        "metadata": {
                            "method": "htdc",
                            "trigger_rate": trigger_rate_current,
                            "hes_list": stats.get("hes_list", []), 
                            "triggered_flags": stats.get("triggered_flags", []), 
                            "avg_w": stats.get("avg_w", 0.0),
                            "avg_hes": stats.get("avg_hes", 0.0),
                            "htdc_topk": args.htdc_topk,
                            "htdc_delta": args.htdc_delta,
                            "htdc_w_min": args.htdc_w_min,
                            "lambda_v": args.htdc_lambda_v,
                            "lambda_x": args.htdc_lambda_x,
                            "htdc_v0_scale": args.htdc_v0_scale, 
                        },
                    }
                )
                + "\n"
            )
            ans_file.flush()
            
    if global_stat["n"] > 0:
        final_avg_tr = global_stat["trigger_rate_sum"] / global_stat["n"]
        print(f"\n[Done] total={global_stat['n']} final_avg_trigger_rate={final_avg_tr:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="vicuna_v1")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_beams", type=int, default=1)  
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-map", dest="device_map", type=str, default=None)
    parser.add_argument("--debug-every", type=int, default=0, help="Print debug info every N samples.")

    # HTDC: Prompts / Probes
    parser.add_argument(
        "--htdc_x0_template",
        type=str,
        default="Please output one short English sentence.",
        help="Semantic-nullification template for X0 probe.",
    )
    
    parser.add_argument(
        "--htdc_v0_scale",
        type=float,
        default=0.0,
        help="Standard deviation of Gaussian noise for V0 probe.",
    )

    # HTDC: Hesitation Parameters
    parser.add_argument("--htdc_topk", type=int, default=32)
    parser.add_argument("--htdc_tau_kw", type=float, default=1.0)
    parser.add_argument("--htdc_momentum", type=float, default=0.9)
    parser.add_argument("--htdc_spike_th", type=float, default=0.25)
    parser.add_argument("--htdc_late_ratio", type=float, default=0.5)
    parser.add_argument("--htdc_hes_gamma", type=float, default=1.0)
    parser.add_argument("--htdc_delta", type=float, default=0.55)
    parser.add_argument("--htdc_T_hes", type=float, default=0.1)
    parser.add_argument("--htdc_w_min", type=float, default=0.35)
    parser.add_argument("--htdc_layers_k", type=int, default=8)
    parser.add_argument("--htdc_layer_stride", type=int, default=1)

    # HTDC: Optional Gap Gate
    parser.add_argument("--htdc_use_gap_gate", action="store_true")
    parser.add_argument("--htdc_gap_u", type=float, default=2.0)
    parser.add_argument("--htdc_T_gap", type=float, default=0.5)

    # HTDC: Calibration Weights + APC + Hysteresis
    parser.add_argument("--htdc_lambda_v", type=float, default=1.0)
    parser.add_argument("--htdc_lambda_x", type=float, default=0.5)
    parser.add_argument("--htdc_eps", type=float, default=0.0)
    parser.add_argument(
        "--htdc_apc_k", type=int, default=200,
        help="Adaptive Plausibility Constraint: mask out tokens beyond top-k of full branch."
    )

    args = parser.parse_args()

    eval_model(args)