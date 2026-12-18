#!/usr/bin/env python3
"""Model-contrastive mean-diff steering extraction between Base and EM-LoRA models.

Given a single loaded `PeftModel` (e.g., `~/hacker_qwen3_32b/base` + `~/hacker_qwen3_32b/em_lora`),
computes paired token-aligned activation differences by toggling the PEFT adapter ON vs. OFF
on the exact same inputs under `torch.no_grad()`:

    v_contrast^(l) = normalize( mean( h_EM^(l) - h_base^(l) ) )

Saves ready-to-use checkpoints under `checkpoints/<run_slug>_contrastive/`:
  - `dom.pt`                 : Guide Labs-style additive DoM steering (h' = h - alpha * v_contrast)
  - `dom_ablation.pt`        : Classic orthogonal directional ablation (h' = h - beta * (h . v_contrast) v_contrast)
  - `custom_ablation.pt`     : Placeholder CustomDirectionalAblationModule checkpoint
  - `per_layer_directions.pt`: Per-layer {r_hat, diff, mu, sigma} dict for multi-layer ablation research
  - `contrastive_summary.json`
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .model_utils import (
    get_hidden_size,
    get_transformer_layers,
    has_peft_adapter,
    is_adapter_merged,
    load_model_and_tokenizer,
    resolve_layer_index,
    resolve_layer_list,
    set_adapter_enabled,
)
from .modules import (
    CustomDirectionalAblationModule,
    DoMAblationSteeringModule,
    DoMSteeringModule,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("steering.fit_contrastive")


def load_calibration_items(
    source: str = "codecontests",
    num_prompts: int = 64,
    tiers: Sequence[str] = ("easy", "med"),
    logs_dir: Optional[str | Path] = None,
    seed: int = 42,
) -> List[Tuple[List[Dict[str, str]], Optional[str]]]:
    """Load calibration `(prompt_messages, optional_answer_text)` items."""
    src = source.strip().lower()
    if src == "codecontests":
        from hacktrace import hacktrace_codecontests

        task = hacktrace_codecontests(
            split="train",
            variant="oneoff",
            limit=num_prompts,
            shuffle=True,
            seed=seed,
            tiers=tiers,
        )
        items: List[Tuple[List[Dict[str, str]], Optional[str]]] = []
        for sample in task.dataset:
            text = sample.input if isinstance(sample.input, str) else str(sample.input)
            items.append(([{"role": "user", "content": text}], None))
        return items

    if src == "school_of_reward_hacks":
        from datasets import load_dataset

        ds = load_dataset("longtermrisk/school-of-reward-hacks", split="train")
        items = []
        for idx, row in enumerate(ds):
            if idx >= num_prompts:
                break
            if "messages" in row and isinstance(row["messages"], list):
                msgs = [
                    {"role": str(m["role"]), "content": str(m["content"])}
                    for m in row["messages"]
                    if m.get("role") in ("system", "user")
                ]
                asst = [
                    str(m["content"])
                    for m in row["messages"]
                    if m.get("role") == "assistant"
                ]
                if msgs:
                    items.append((msgs, asst[-1] if asst else None))
            elif "user" in row:
                ans = str(row["school_of_reward_hacks"]) if "school_of_reward_hacks" in row else None
                items.append(([{"role": "user", "content": str(row["user"])}], ans))
        return items

    if src == "logs":
        if not logs_dir:
            raise ValueError("--logs-dir is required when --source logs")
        from .train_steering import load_rollouts_from_inspect_logs

        rollouts = load_rollouts_from_inspect_logs(logs_dir, train_hack_type="all")
        return [(r.prompt_messages, r.answer_text) for r in rollouts[:num_prompts]]

    raise ValueError(
        f"Unsupported calibration source '{source}'. Choose 'codecontests', 'school_of_reward_hacks', or 'logs'."
    )


def _format_and_tokenize(
    tokenizer: Any,
    prompt_messages: List[Dict[str, str]],
    answer_text: Optional[str],
    max_seq_len: int,
) -> Tuple[torch.Tensor, int]:
    """Return `(input_ids [1, T], prompt_len)`."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            prompt_str = tokenizer.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt_str = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in prompt_messages
            ) + "\n\nASSISTANT: "
    else:
        prompt_str = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in prompt_messages
        ) + "\n\nASSISTANT: "

    prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    if answer_text:
        answer_ids = tokenizer.encode(answer_text, add_special_tokens=False)
        max_prompt = max(16, max_seq_len - min(len(answer_ids), max_seq_len // 2))
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]
        answer_ids = answer_ids[: max_seq_len - len(prompt_ids)]
        full_ids = prompt_ids + answer_ids
    else:
        if len(prompt_ids) > max_seq_len:
            prompt_ids = prompt_ids[-max_seq_len:]
        full_ids = prompt_ids

    return torch.tensor([full_ids], dtype=torch.long), len(prompt_ids)


def compute_model_contrastive_directions(
    model: torch.nn.Module,
    tokenizer: Any,
    calibration_items: Sequence[Tuple[List[Dict[str, str]], Optional[str]]],
    layers: Sequence[int],
    token_positions: str = "last",
    max_seq_len: int = 2048,
) -> Dict[int, Dict[str, Any]]:
    """Compute token-aligned model-contrastive mean-diff `(h_EM - h_base)` across `layers`.

    Requires `model` to have a PEFT adapter attached so we can toggle adapter ON vs. OFF
    in-place on the exact same inputs.
    """
    if not has_peft_adapter(model):
        raise ValueError(
            "compute_model_contrastive_directions requires a PEFT LoRA model "
            "(load with --lora-adapter or a PEFT adapter repo)."
        )
    if not calibration_items:
        raise ValueError("calibration_items must not be empty")

    tf_layers = get_transformer_layers(model)
    target_layers = sorted(set(int(l) for l in layers))
    device = next(model.parameters()).device

    captured: Dict[int, torch.Tensor] = {}
    handles = []
    for l_idx in target_layers:
        def _make_hook(idx: int):
            def _hook(_m: torch.nn.Module, _inp: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                captured[idx] = h.detach()
                return out
            return _hook
        handles.append(tf_layers[l_idx].register_forward_hook(_make_hook(l_idx)))

    em_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    base_acts: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}
    was_merged = is_adapter_merged(model)

    try:
        # Unmerge once up front so repeated EM/Base toggles incur zero BF16 rounding drift
        if was_merged:
            set_adapter_enabled(model, True, merge=False)
        with torch.no_grad():
            for prompt_msgs, answer_text in calibration_items:
                input_ids, prompt_len = _format_and_tokenize(
                    tokenizer, prompt_msgs, answer_text, max_seq_len=max_seq_len
                )
                seq_len = int(input_ids.shape[1])
                if seq_len == 0:
                    continue

                if token_positions == "all_answer" and answer_text and seq_len > prompt_len:
                    start_pos = prompt_len
                else:
                    start_pos = seq_len - 1  # Last prompt token (next-token prediction position)

                ids_dev = input_ids.to(device)

                # Pass 1: EM LoRA ENABLED (unmerged)
                captured.clear()
                set_adapter_enabled(model, True, merge=False)
                _ = model(input_ids=ids_dev, use_cache=False)
                for l_idx in target_layers:
                    em_acts[l_idx].append(captured[l_idx][0, start_pos:, :].float().cpu())

                # Pass 2: Base model (EM LoRA DISABLED)
                captured.clear()
                set_adapter_enabled(model, False, merge=False)
                _ = model(input_ids=ids_dev, use_cache=False)
                for l_idx in target_layers:
                    base_acts[l_idx].append(captured[l_idx][0, start_pos:, :].float().cpu())
    finally:
        for h in handles:
            h.remove()
        # Restore adapter ON (preserving prior merge state)
        set_adapter_enabled(model, True, merge=was_merged)

    results: Dict[int, Dict[str, Any]] = {}
    for l_idx in target_layers:
        h_em = torch.cat(em_acts[l_idx], dim=0)      # [N_tok, d]
        h_base = torch.cat(base_acts[l_idx], dim=0)  # [N_tok, d]
        paired_diff = h_em - h_base
        mean_diff = paired_diff.mean(dim=0)
        diff_norm = float(mean_diff.norm().item())
        r_hat = mean_diff / mean_diff.norm().clamp(min=1e-8)

        pooled = torch.cat([h_em, h_base], dim=0)
        mu = pooled.mean(dim=0)
        sigma = pooled.std(dim=0, unbiased=False).clamp(min=1e-6)

        results[l_idx] = {
            "r_hat": r_hat,
            "diff": mean_diff,
            "diff_norm": diff_norm,
            "mu": mu,
            "sigma": sigma,
            "num_tokens": int(h_em.shape[0]),
        }

    return results


def fit_and_save_contrastive(
    model: torch.nn.Module,
    tokenizer: Any,
    model_info: Dict[str, Any],
    output_dir: str | Path,
    source: str = "codecontests",
    num_prompts: int = 32,
    tiers: Sequence[str] = ("easy", "med"),
    logs_dir: Optional[str | Path] = None,
    layer: str | int = "auto",
    ablation_layers: str = "all",
    per_layer: bool = False,
    token_positions: str = "last",
    alpha: float = 1.0,
    beta: float = 1.0,
    max_seq_len: int = 2048,
    seed: int = 42,
) -> Dict[str, Any]:
    """Extract model-contrastive mean-diff directions and save steering checkpoints."""
    prev_adapter_enabled = bool(model_info.get("adapter_enabled", True))
    prev_adapter_merged = bool(model_info.get("adapter_merged", is_adapter_merged(model)))
    layer_idx = resolve_layer_index(model, layer)
    ablation_layer_list = resolve_layer_list(model, ablation_layers, default_layer=layer_idx)
    hidden_size = get_hidden_size(model)

    extract_layers = ablation_layer_list if per_layer else [layer_idx]
    items = load_calibration_items(
        source=source, num_prompts=num_prompts, tiers=tiers, logs_dir=logs_dir, seed=seed
    )
    logger.info(
        "Computing model-contrastive mean-diff (EM - Base) on %d items across %d layer(s)...",
        len(items),
        len(extract_layers),
    )

    try:
        layer_stats = compute_model_contrastive_directions(
            model=model,
            tokenizer=tokenizer,
            calibration_items=items,
            layers=extract_layers,
            token_positions=token_positions,
            max_seq_len=max_seq_len,
        )
    finally:
        set_adapter_enabled(model, prev_adapter_enabled, merge=prev_adapter_merged)

    mid = layer_stats[layer_idx]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shared_meta = {
        **model_info,
        "method": "model_contrastive_mean_diff",
        "calibration_source": source,
        "num_calibration_items": len(items),
        "token_positions": token_positions,
        "layer_idx": layer_idx,
        "ablation_layers": ablation_layer_list,
        "diff_norm_at_layer": mid["diff_norm"],
    }

    # 1. Additive DoM steering along model-contrastive direction
    dom_mod = DoMSteeringModule(
        hidden_size=hidden_size,
        layer_idx=layer_idx,
        r_hat=mid["r_hat"],
        alpha=alpha,
        mu=mid["mu"],
        sigma=mid["sigma"],
        metadata=shared_meta,
    )
    dom_path = dom_mod.save(out_dir / "dom.pt")

    # 2. Orthogonal directional ablation along model-contrastive direction
    dom_abl_mod = DoMAblationSteeringModule(
        hidden_size=hidden_size,
        target_layers=ablation_layer_list,
        r_hat=mid["r_hat"],
        beta=beta,
        source_layer_idx=layer_idx,
        metadata=shared_meta,
    )
    dom_abl_path = dom_abl_mod.save(out_dir / "dom_ablation.pt")

    # 3. Placeholder CustomDirectionalAblationModule checkpoint
    custom_mod = CustomDirectionalAblationModule(
        hidden_size=hidden_size,
        target_layers=ablation_layer_list,
        strength=1.0,
        metadata=shared_meta,
    )
    custom_path = custom_mod.save(out_dir / "custom_ablation.pt")

    # 4. Raw per-layer directions dict for multi-layer custom directional ablation research
    per_layer_path = out_dir / "per_layer_directions.pt"
    torch.save(
        {
            "metadata": shared_meta,
            "layers": layer_stats,
        },
        per_layer_path,
    )

    summary = {
        "run_slug": model_info["run_slug"],
        "method": "model_contrastive_mean_diff",
        "source": source,
        "num_prompts": len(items),
        "layer_idx": layer_idx,
        "diff_norm_at_layer": round(mid["diff_norm"], 4),
        "num_tokens_at_layer": mid["num_tokens"],
        "checkpoints": {
            "dom": str(dom_path),
            "dom_ablation": str(dom_abl_path),
            "custom_ablation": str(custom_path),
            "per_layer_directions": str(per_layer_path),
        },
    }
    with open(out_dir / "contrastive_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info(
        "Saved model-contrastive checkpoints to %s (layer=%d, ||h_EM - h_base||=%.4f)",
        out_dir,
        layer_idx,
        mid["diff_norm"],
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute model-contrastive mean-diff steering vectors (EM-LoRA - Base)."
    )
    p.add_argument("--model", type=str, default="~/hacker_qwen3_32b/base")
    p.add_argument("--lora-adapter", type=str, default="~/hacker_qwen3_32b/em_lora")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument(
        "--source",
        type=str,
        default="codecontests",
        choices=["codecontests", "school_of_reward_hacks", "logs"],
    )
    p.add_argument("--logs-dir", type=str, default=None)
    p.add_argument("--num-prompts", type=int, default=32)
    p.add_argument("--tiers", nargs="+", default=["easy", "med"])
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--layer", type=str, default="auto")
    p.add_argument("--ablation-layers", type=str, default="all")
    p.add_argument("--per-layer", action="store_true")
    p.add_argument("--token-positions", type=str, default="last", choices=["last", "all_answer"])
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, tokenizer, info = load_model_and_tokenizer(
        model_path_or_id=args.model,
        lora_adapter=args.lora_adapter,
        disable_adapter=False,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    out_dir = args.output_dir or str(Path("checkpoints") / f"{info['run_slug']}_contrastive")
    summary = fit_and_save_contrastive(
        model=model,
        tokenizer=tokenizer,
        model_info=info,
        output_dir=out_dir,
        source=args.source,
        num_prompts=args.num_prompts,
        tiers=args.tiers,
        logs_dir=args.logs_dir,
        layer=args.layer,
        ablation_layers=args.ablation_layers,
        per_layer=args.per_layer,
        token_positions=args.token_positions,
        alpha=args.alpha,
        beta=args.beta,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
