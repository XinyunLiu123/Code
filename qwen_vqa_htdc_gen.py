#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HTDC (Hesitation-Triggered Differential Calibration) — Generative Mode for Qwen-VL
Adapted for open-ended generation benchmarks like CHAIR and MM-Vet.

Adapts to Qwen2-VL / Qwen2.5-VL / Qwen3-VL architectures.
Includes rigorous `cache_position` tracking to prevent Qwen backend out-of-bounds errors 
during intermittent probe triggering.
"""

import argparse
import json
import math
import os
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import shortuuid

from transformers import AutoProcessor, AutoModelForVision2Seq

def split_list(lst, n: int):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]

def get_chunk(lst, n: int, k: int):
    return split_list(lst, n)[k]

def _top_p_sample(logits_1d: torch.Tensor, top_p: float) -> torch.Tensor:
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

def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)

def _safe_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a = a.float()
    b = b.float()
    denom = (a.norm(p=2) * b.norm(p=2)).clamp_min(eps)
    return torch.dot(a, b) / denom

def _get_lm_head_and_norm(model):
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

def _project_to_topk_logits(*, hidden_last, lm_head, final_norm, topk_ids) -> torch.Tensor:
    h = hidden_last
    if final_norm is not None: h = final_norm(h)
    W = getattr(lm_head, "weight", None)
    if W is None:
        return lm_head(h).index_select(dim=-1, index=topk_ids)
    h = h.to(dtype=W.dtype)
    Wk = W.index_select(dim=0, index=topk_ids)
    logits_k = h @ Wk.t()
    bias = getattr(lm_head, "bias", None)
    if bias is not None:
        logits_k = logits_k + bias.index_select(dim=0, index=topk_ids)
    return logits_k

def make_distorted_image(image: Image.Image, scale: float) -> Image.Image:
    if scale <= 0.0: return image
    img_array = np.array(image).astype(np.float32) / 255.0
    noise = np.random.normal(loc=0.0, scale=scale, size=img_array.shape)
    noisy_img = np.clip(img_array + noise, 0.0, 1.0) * 255.0
    return Image.fromarray(noisy_img.astype(np.uint8))

def prepare_qwen_inputs(processor, text_prompt: str, image: Optional[Image.Image], device: torch.device, max_pixels: int):
    messages = []
    content = []
    if image is not None:
        MAX_EDGE = 1024 
        if max(image.size) > MAX_EDGE:
            ratio = MAX_EDGE / max(image.size)
            image = image.resize((int(image.size[0] * ratio), int(image.size[1] * ratio)), Image.Resampling.LANCZOS)
        content.append({"type": "image", "image": image})
        
    content.append({"type": "text", "text": text_prompt})
    messages.append({"role": "user", "content": content})

    text_input = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    processor_kwargs = {"text": [text_input], "padding": True, "return_tensors": "pt"}
    if image is not None: processor_kwargs["images"] = [image]
    if max_pixels is not None: processor_kwargs["max_pixels"] = max_pixels

    return {k: v.to(device) for k, v in processor(**processor_kwargs).items()}

@dataclass
class ProbeCache:
    prompt_ids: torch.Tensor
    attention_mask: torch.Tensor
    pixel_values: Optional[torch.Tensor] = None
    image_grid_thw: Optional[torch.Tensor] = None
    past_key_values: Any = None
    cached_gen_len: int = 0

    def ensure_prefix(self, model, generated_ids: List[int], device: torch.device) -> torch.Tensor:
        gen_len = len(generated_ids)

        if gen_len > 0:
            gen = torch.tensor([generated_ids], device=device, dtype=torch.long)
            current_ids = torch.cat([self.prompt_ids, gen], dim=1)
            current_mask = torch.cat([self.attention_mask, torch.ones_like(gen)], dim=1)
        else:
            current_ids = self.prompt_ids
            current_mask = self.attention_mask

        # Strictly track cache_position to prevent Qwen backend out-of-bounds errors.
        if self.past_key_values is None:
            # Initial prefill
            cache_position = torch.arange(current_ids.shape[1], device=device)
        else:
            # Handle multi-token concurrent filling due to intermittent trigger hibernation
            if gen_len == self.cached_gen_len:
                cache_position = torch.tensor([current_ids.shape[1] - 1], device=device)
            else:
                start_pos = self.prompt_ids.shape[1] + self.cached_gen_len
                end_pos = current_ids.shape[1]
                cache_position = torch.arange(start_pos, end_pos, device=device)

        model_inputs = model.prepare_inputs_for_generation(
            input_ids=current_ids,
            past_key_values=self.past_key_values,
            attention_mask=current_mask,
            pixel_values=self.pixel_values,
            image_grid_thw=self.image_grid_thw,
            cache_position=cache_position 
        )

        out = model(**model_inputs, output_hidden_states=False, return_dict=True)
        self.past_key_values = out.past_key_values
        self.cached_gen_len = gen_len
        return out.logits[:, -1, :]

def compute_hesitation(*, model, full_logits, full_hidden_states, topk, tau_kw, momentum, spike_th, late_ratio, hes_gamma, layers_k, layer_stride, device):
    k = max(2, int(topk))
    topk_ids = torch.topk(full_logits, k=k, dim=-1).indices[0]
    lm_head, final_norm = _get_lm_head_and_norm(model)
    hs = full_hidden_states
    num_layers = len(hs) - 1
    if num_layers <= 1: return 0.0, 0.0, 0.0

    lk, stride = max(2, int(layers_k)), max(1, int(layer_stride))
    start_layer = max(1, num_layers - lk + 1)
    sampled = list(range(start_layer, num_layers + 1, stride))
    if len(sampled) < 2: sampled = list(range(max(1, num_layers - 1), num_layers + 1))

    q_list = []
    for li in sampled:
        logits_k = _project_to_topk_logits(hidden_last=hs[li][:, -1, :], lm_head=lm_head, final_norm=final_norm, topk_ids=topk_ids)
        q_list.append(F.softmax(logits_k / float(tau_kw), dim=-1)[0])

    s_list, prev_mom = [], torch.zeros_like(q_list[0])
    for i in range(1, len(q_list)):
        dq = q_list[i] - q_list[i - 1]
        mom = momentum * prev_mom + (1.0 - momentum) * dq
        s_list.append(1.0 - _safe_cosine(dq, mom))
        prev_mom = mom

    if not s_list: return 0.0, 0.0, 0.0
    start = int((1.0 - min(max(float(late_ratio), 0.1), 1.0)) * len(s_list))
    late_t = torch.stack([x.to(device=device) for x in (s_list[start:] if start < len(s_list) else s_list)])
    core = late_t.mean()
    return float((late_t > float(spike_th)).float().mean() + float(hes_gamma) * core), float(core), float((late_t > float(spike_th)).float().mean())

@torch.inference_mode()
def htdc_generate(*, model, tokenizer, inputs_full, inputs_v0, inputs_x0, max_new_tokens, temperature, top_p, htdc_topk, htdc_tau_kw, htdc_momentum, htdc_spike_th, htdc_late_ratio, htdc_hes_gamma, htdc_delta, htdc_T_hes, htdc_w_min, htdc_lambda_v, htdc_lambda_x, htdc_eps, htdc_layers_k, htdc_layer_stride, htdc_use_gap_gate, htdc_gap_u, htdc_T_gap, htdc_apc_k, device):
    eos_tokens = [tokenizer.eos_token_id] if tokenizer.eos_token_id else [151645]
    if 151645 not in eos_tokens: eos_tokens.append(151645)

    current_ids_full = inputs_full["input_ids"]
    current_mask_full = inputs_full.get("attention_mask", torch.ones_like(current_ids_full))
    past_full = None

    cache_v0 = ProbeCache(inputs_v0["input_ids"], inputs_v0.get("attention_mask"), inputs_v0.get("pixel_values"), inputs_v0.get("image_grid_thw"))
    cache_x0 = ProbeCache(inputs_x0["input_ids"], inputs_x0.get("attention_mask"), inputs_x0.get("pixel_values"), inputs_x0.get("image_grid_thw"))

    generated, stats = [], {"steps": 0.0, "trigger_steps": 0.0, "avg_w": 0.0, "avg_hes": 0.0}

    for step in range(int(max_new_tokens)):
        stats["steps"] += 1.0

        # Inject cache_position for the full branch to prevent OOB
        cache_position = torch.arange(current_ids_full.shape[1], device=device) if past_full is None else torch.tensor([current_ids_full.shape[1] - 1], device=device)

        model_inputs = model.prepare_inputs_for_generation(
            input_ids=current_ids_full,
            past_key_values=past_full,
            attention_mask=current_mask_full,
            pixel_values=inputs_full.get("pixel_values"),
            image_grid_thw=inputs_full.get("image_grid_thw"),
            cache_position=cache_position 
        )
        out_full = model(**model_inputs, output_hidden_states=True, return_dict=True)
        past_full = out_full.past_key_values
        logits_full, hidden_states = out_full.logits[:, -1, :], out_full.hidden_states

        hes, core, spike = compute_hesitation(model=model, full_logits=logits_full, full_hidden_states=hidden_states, topk=htdc_topk, tau_kw=htdc_tau_kw, momentum=htdc_momentum, spike_th=htdc_spike_th, late_ratio=htdc_late_ratio, hes_gamma=htdc_hes_gamma, layers_k=htdc_layers_k, layer_stride=htdc_layer_stride, device=device)
        stats["avg_hes"] += hes

        w = _sigmoid(torch.tensor((hes - float(htdc_delta)) / max(float(htdc_T_hes), 1e-6), device=device)).clamp(0, 1)
        if htdc_use_gap_gate:
            top2 = torch.topk(logits_full, k=2, dim=-1).values[0]
            w = (w * _sigmoid((float(htdc_gap_u) - (top2[0] - top2[1]).float()) / max(float(htdc_T_gap), 1e-6))).clamp(0, 1)

        w_val = float(w.item())
        stats["avg_w"] += w_val

        next_full_id = int(_top_p_sample((logits_full[0] / float(temperature)), float(top_p)).item()) if temperature > 0 else int(torch.argmax(logits_full, dim=-1).item())

        if w_val <= float(htdc_w_min):
            next_id = next_full_id
        else:
            stats["trigger_steps"] += 1.0
            logits_v0 = cache_v0.ensure_prefix(model, generated, device)
            logits_x0 = cache_x0.ensure_prefix(model, generated, device)

            # Differential calibration in probability space
            logp_full, logp_v0, logp_x0 = F.log_softmax(logits_full, dim=-1), F.log_softmax(logits_v0, dim=-1), F.log_softmax(logits_x0, dim=-1)
            z_cal = logp_full + w * (float(htdc_lambda_v) * (logp_full - logp_v0) + float(htdc_lambda_x) * (logp_full - logp_x0))

            # Adaptive Plausibility Constraint (APC)
            apc_k = min(int(htdc_apc_k), z_cal.shape[-1])
            min_logit = torch.topk(logits_full, k=apc_k, dim=-1).values[:, -1].unsqueeze(-1)
            z_cal[logits_full < min_logit] = -float('inf')

            next_cal_id = int(_top_p_sample((z_cal[0] / float(temperature)), float(top_p)).item()) if temperature > 0 else int(torch.argmax(z_cal, dim=-1).item())
            next_id = next_full_id if (next_cal_id != next_full_id and float((z_cal[0, next_cal_id] - z_cal[0, next_full_id]).item()) < float(htdc_eps)) else next_cal_id

        generated.append(next_id)
        if next_id in eos_tokens: break

        current_ids_full = torch.cat([current_ids_full, torch.tensor([[next_id]], device=device)], dim=1)
        current_mask_full = torch.cat([current_mask_full, torch.ones((1, 1), device=device, dtype=current_mask_full.dtype)], dim=1)

    if stats["steps"] > 0:
        stats["avg_w"] /= stats["steps"]
        stats["avg_hes"] /= stats["steps"]
    stats["trigger_rate"] = (stats["trigger_steps"] / stats["steps"]) if stats["steps"] > 0 else 0.0

    return torch.cat([inputs_full["input_ids"], torch.tensor([generated], device=device, dtype=torch.long)], dim=1), stats

def eval_model(args):
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    try:
        model = AutoModelForVision2Seq.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map=args.device_map or "auto", trust_remote_code=True, attn_implementation="flash_attention_2")
    except Exception:
        model = AutoModelForVision2Seq.from_pretrained(args.model_path, device_map=args.device_map or "auto", trust_remote_code=True)
    model.eval()

    questions = get_chunk([json.loads(q) for q in open(os.path.expanduser(args.question_file), "r")], args.num_chunks, args.chunk_idx)
    os.makedirs(os.path.dirname(os.path.expanduser(args.answers_file)), exist_ok=True)
    global_stat = {"n": 0, "trigger_rate_sum": 0.0}

    with open(os.path.expanduser(args.answers_file), "w") as ans_file:
        for line in tqdm(questions):
            global_stat["n"] += 1
            qid, qs = line.get("question_id", line.get("id")), line["text"]
            image = Image.open(os.path.join(args.image_folder, line["image"])).convert("RGB")

            inputs_full = prepare_qwen_inputs(processor, qs, image, device, args.max_pixels)
            inputs_x0 = prepare_qwen_inputs(processor, args.htdc_x0_template, image, device, args.max_pixels)
            inputs_v0 = prepare_qwen_inputs(processor, qs, make_distorted_image(image, args.htdc_v0_scale), device, args.max_pixels) if args.htdc_v0_scale > 0.0 else inputs_full

            full_seq, stats = htdc_generate(
                model=model, 
                tokenizer=processor.tokenizer, 
                inputs_full=inputs_full, 
                inputs_v0=inputs_v0, 
                inputs_x0=inputs_x0, 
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
                htdc_apc_k=args.htdc_apc_k,
                device=device
            )

            outputs = processor.tokenizer.decode(full_seq[0, inputs_full["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            if "<|im_end|>" in outputs: outputs = outputs.split("<|im_end|>")[0].strip()
            global_stat["trigger_rate_sum"] += stats.get("trigger_rate", 0.0)

            if args.debug_every > 0 and (global_stat["n"] % int(args.debug_every) == 0):
                avg_tr_so_far = global_stat["trigger_rate_sum"] / global_stat["n"]
                tqdm.write(
                    f"\n[DEBUG] n={global_stat['n']} "
                    f"cur_trigger_rate={stats.get('trigger_rate', 0.0):.3f} "
                    f"avg_trigger_rate={avg_tr_so_far:.3f} "
                    f"hes={stats.get('avg_hes', 0.0):.3f} "
                    f"w_avg={stats.get('avg_w', 0.0):.3f}"
                )

            ans_file.write(json.dumps({
                "question_id": qid, 
                "prompt": qs, 
                "text": outputs, 
                "answer_id": shortuuid.uuid(), 
                "model_id": args.model_path.split("/")[-1], 
                "metadata": {
                    "method": "htdc", 
                    "trigger_rate": stats.get("trigger_rate", 0.0), 
                    "avg_w": stats.get("avg_w", 0.0), 
                    "avg_hes": stats.get("avg_hes", 0.0), 
                    "htdc_topk": args.htdc_topk, 
                    "htdc_delta": args.htdc_delta, 
                    "htdc_w_min": args.htdc_w_min, 
                    "lambda_v": args.htdc_lambda_v, 
                    "lambda_x": args.htdc_lambda_x, 
                    "htdc_v0_scale": args.htdc_v0_scale
                }
            }) + "\n")
            ans_file.flush()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--image-folder", type=str, required=True)
    parser.add_argument("--question-file", type=str, required=True)
    parser.add_argument("--answers-file", type=str, required=True)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--device-map", dest="device_map", type=str, default=None)
    parser.add_argument("--debug-every", type=int, default=0)
    parser.add_argument("--htdc_x0_template", type=str, default="Please output one short English sentence.")
    parser.add_argument("--htdc_v0_scale", type=float, default=0.5)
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
    parser.add_argument("--htdc_use_gap_gate", action="store_true")
    parser.add_argument("--htdc_gap_u", type=float, default=2.0)
    parser.add_argument("--htdc_T_gap", type=float, default=0.5)
    parser.add_argument("--htdc_lambda_v", type=float, default=1.0)
    parser.add_argument("--htdc_lambda_x", type=float, default=0.5)
    parser.add_argument("--htdc_eps", type=float, default=0.0)
    parser.add_argument("--htdc_apc_k", type=int, default=200, help="Adaptive Plausibility Constraint: mask out tokens beyond top-k.")
    args = parser.parse_args()
    eval_model(args)