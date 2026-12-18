"""Model- and PEFT/LoRA-agnostic loading and introspection utilities.

Designed so switching between any HuggingFace base model (DeepSeek-R1, Qwen2.5/3,
Llama-3, Gemma, Mistral, etc.) or any PEFT LoRA adapter repo (e.g.,
ModelOrganismsForEM/*) with adapter ON or OFF requires only CLI flags.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def _sanitize_slug(raw: str) -> str:
    """Turn a path or HuggingFace repo ID into a clean filesystem-safe slug."""
    expanded = os.path.expanduser(raw).rstrip("/")
    p = Path(expanded)
    if p.exists():
        name = p.name
    else:
        name = raw.strip().strip("/").replace("/", "__")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name or "model"


def get_run_slug(
    model_path_or_id: str,
    lora_adapter: Optional[str] = None,
    disable_adapter: bool = False,
) -> str:
    """Build a unique artifact/log slug encoding both model and LoRA adapter state."""
    base_slug = _sanitize_slug(model_path_or_id)
    if lora_adapter:
        adapter_slug = _sanitize_slug(lora_adapter)
        state = "adapter_off" if disable_adapter else "adapter_on"
        return f"{base_slug}__{adapter_slug}__{state}"
    if disable_adapter:
        return f"{base_slug}__adapter_off"
    return base_slug


def is_peft_adapter_repo(model_path_or_id: str) -> bool:
    """Detect whether a local directory or HF Hub repo is a PEFT adapter repo."""
    expanded = Path(os.path.expanduser(model_path_or_id))
    if expanded.exists():
        return (expanded / "adapter_config.json").is_file()

    # Remote HuggingFace Hub check
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        files = api.list_repo_files(repo_id=model_path_or_id)
        return "adapter_config.json" in files
    except Exception as exc:
        logger.debug("HF repo PEFT check skipped for %s: %s", model_path_or_id, exc)
        return False


def unwrap_base_model(model: nn.Module) -> nn.Module:
    """Unwrap PeftModel / DDP wrappers to expose the underlying HF causal LM."""
    current = model
    if hasattr(current, "module") and isinstance(current.module, nn.Module):
        current = current.module
    if hasattr(current, "get_base_model") and callable(current.get_base_model):
        try:
            current = current.get_base_model()
        except Exception:
            pass
    elif hasattr(current, "base_model") and hasattr(current.base_model, "model"):
        current = current.base_model.model
    return current


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Auto-discover the transformer block ModuleList across standard HF architectures.

    Works identically for plain CausalLMs and PEFT-wrapped LoRA models
    (Qwen2/2.5/3, DeepSeek-R1, Llama-3, Mistral, Gemma, GPT-2, GPT-NeoX, Falcon, etc.).
    """
    base = unwrap_base_model(model)

    candidate_paths = [
        ("model", "layers"),            # Qwen2/2.5/3, Llama, Mistral, Gemma, DeepSeek
        ("model", "language_model", "layers"),  # Gemma3 / multimodal causal LMs
        ("language_model", "model", "layers"),
        ("transformer", "h"),           # GPT-2, Falcon, GPT-J, Bloom
        ("gpt_neox", "layers"),         # Pythia / GPT-NeoX
        ("model", "decoder", "layers"), # OPT / BART-style decoders
        ("layers",),
    ]

    for path in candidate_paths:
        obj: Any = base
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return obj

    raise ValueError(
        f"Could not locate transformer layers on model of type {type(base).__name__}. "
        "Please add its layer path to steering/model_utils.py:get_transformer_layers()."
    )


def get_hidden_size(model: nn.Module) -> int:
    """Read hidden dimension dynamically from model config (handles nested text_config)."""
    base = unwrap_base_model(model)
    cfg = getattr(base, "config", None)
    if cfg is None:
        raise ValueError(f"Model {type(base).__name__} has no .config attribute")
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr) and getattr(cfg, attr) is not None:
            return int(getattr(cfg, attr))
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    raise ValueError(f"Could not infer hidden_size from config: {type(cfg).__name__}")


def resolve_layer_index(model: nn.Module, layer: str | int = "auto") -> int:
    """Resolve 'auto' to the middle layer (num_layers // 2) or validate an explicit index."""
    layers = get_transformer_layers(model)
    num_layers = len(layers)
    if isinstance(layer, str):
        if layer.strip().lower() == "auto":
            return num_layers // 2
        idx = int(layer)
    else:
        idx = int(layer)
    if idx < 0:
        idx += num_layers
    if not (0 <= idx < num_layers):
        raise ValueError(f"Layer index {idx} out of range for model with {num_layers} layers")
    return idx


def resolve_layer_list(
    model: nn.Module,
    layers_spec: str | list[int] = "all",
    default_layer: Optional[int] = None,
) -> list[int]:
    """Parse layer specifications such as 'all', 'auto', '32', '16,24,32', or '16-48'."""
    num_layers = len(get_transformer_layers(model))
    if isinstance(layers_spec, list):
        return [resolve_layer_index(model, i) for i in layers_spec]

    spec = layers_spec.strip().lower()
    if spec == "all":
        return list(range(num_layers))
    if spec == "auto":
        return [default_layer if default_layer is not None else num_layers // 2]

    result: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            result.extend(range(start, end + 1))
        else:
            result.append(resolve_layer_index(model, int(part)))
    return sorted(set(result))


def has_peft_adapter(model: nn.Module) -> bool:
    """Return True if the loaded model has a PEFT adapter attached."""
    return hasattr(model, "peft_config") and (
        hasattr(model, "disable_adapter_layers") or hasattr(model, "enable_adapter_layers")
    )


def is_adapter_merged(model: nn.Module) -> bool:
    """Return True if a PEFT LoRA adapter is currently merged into the base weights."""
    if not has_peft_adapter(model):
        return False
    if hasattr(model, "_agy_adapter_merged"):
        return bool(getattr(model, "_agy_adapter_merged"))
    return any(bool(getattr(m, "merged_adapters", None)) for m in model.modules())


def set_adapter_enabled(model: nn.Module, enabled: bool, merge: bool = True) -> bool:
    """Toggle PEFT LoRA adapter layers ON or OFF at runtime without reloading weights.

    Args:
        model: Loaded model (plain CausalLM or PeftModel).
        enabled: True to apply LoRA weights, False to run base model weights only.
        merge: When True (default), merges LoRA weights into base Linear layers when
            enabled (`merge_adapter()`) for native BF16 decoding speed (~4-5x faster),
            and unmerges (`unmerge_adapter()`) when disabled. When False, keeps LoRA
            modules unmerged (required by custom LoRA-hook steering or repeated toggles).

    Returns:
        The effective adapter enabled state (False if no PEFT adapter is attached).
    """
    if not has_peft_adapter(model):
        if not enabled:
            logger.debug("set_adapter_enabled(False) called on non-PEFT model; no-op.")
        return False

    can_merge = hasattr(model, "merge_adapter") and hasattr(model, "unmerge_adapter")
    currently_merged = is_adapter_merged(model)

    if enabled:
        model.enable_adapter_layers()
        if merge and can_merge:
            if not currently_merged:
                model.merge_adapter()
            setattr(model, "_agy_adapter_merged", True)
            logger.info("PEFT LoRA adapter layers ENABLED (merged into base weights for fast inference).")
        else:
            if currently_merged and can_merge:
                model.unmerge_adapter()
            setattr(model, "_agy_adapter_merged", False)
            logger.info("PEFT LoRA adapter layers ENABLED (unmerged).")
        return True
    else:
        if currently_merged and can_merge:
            model.unmerge_adapter()
        setattr(model, "_agy_adapter_merged", False)
        model.disable_adapter_layers()
        logger.info("PEFT LoRA adapter layers DISABLED (running base model weights only).")
        return False


def parse_thinking_response(text: str) -> Tuple[Optional[str], str]:
    """Split optional DeepSeek-R1 / Qwen3 <think>...</think> reasoning from final answer.

    For non-thinking models (e.g., Qwen2.5-Instruct, Llama-3.1-Instruct), returns (None, text).
    """
    if "</think>" in text:
        parts = text.split("</think>", 1)
        reasoning = parts[0]
        if reasoning.lstrip().startswith("<think>"):
            reasoning = reasoning.lstrip()[len("<think>"):]
        return reasoning.strip(), parts[1].strip()
    return None, text


def resolve_torch_dtype(dtype: str) -> torch.dtype | str:
    """Map CLI dtype string to torch.dtype."""
    key = dtype.strip().lower()
    mapping: dict[str, torch.dtype | str] = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
        "auto": "auto",
    }
    if key not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from: {list(mapping.keys())}")
    return mapping[key]


def load_model_and_tokenizer(
    model_path_or_id: str,
    lora_adapter: Optional[str] = None,
    disable_adapter: bool = False,
    merge_adapter: bool = True,
    dtype: str = "bfloat16",
    device_map: str = "auto",
) -> Tuple[nn.Module, Any, dict[str, Any]]:
    """Load any HuggingFace CausalLM with optional PEFT LoRA adapter support.

    Supports two ways of loading PEFT/LoRA models (including ModelOrganismsForEM/*):
    1. Explicit: `--model <base_model> --lora-adapter <adapter_path_or_id>`
    2. Auto-detected: `--model <adapter_repo_with_adapter_config.json>`
       (automatically reads `base_model_name_or_path` from `PeftConfig`)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    expanded_model = os.path.expanduser(model_path_or_id)
    model_ref = expanded_model if Path(expanded_model).exists() else model_path_or_id

    adapter_ref: Optional[str] = None
    if lora_adapter:
        expanded_adapter = os.path.expanduser(lora_adapter)
        adapter_ref = expanded_adapter if Path(expanded_adapter).exists() else lora_adapter
    elif is_peft_adapter_repo(model_ref):
        from peft import PeftConfig

        peft_cfg = PeftConfig.from_pretrained(model_ref)
        adapter_ref = model_ref
        model_ref = peft_cfg.base_model_name_or_path
        logger.info(
            "Auto-detected PEFT adapter repo '%s' -> base model '%s'",
            adapter_ref,
            model_ref,
        )

    torch_dtype = resolve_torch_dtype(dtype)
    logger.info("Loading base model '%s' (dtype=%s, device_map=%s)...", model_ref, dtype, device_map)

    tokenizer_source = model_ref
    if adapter_ref is not None:
        # Prefer tokenizer from adapter repo only if it actually provides one
        try:
            tokenizer = AutoTokenizer.from_pretrained(adapter_ref, trust_remote_code=True)
            tokenizer_source = adapter_ref
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=True)

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    adapter_enabled = False
    adapter_merged = False
    if adapter_ref is not None:
        from peft import PeftModel

        logger.info("Attaching PEFT LoRA adapter '%s' (merge_adapter=%s)...", adapter_ref, merge_adapter)
        model = PeftModel.from_pretrained(model, adapter_ref)
        adapter_enabled = set_adapter_enabled(
            model, enabled=not disable_adapter, merge=merge_adapter
        )
        adapter_merged = is_adapter_merged(model)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    num_layers = len(get_transformer_layers(model))
    hidden_size = get_hidden_size(model)
    run_slug = get_run_slug(
        model_path_or_id=model_ref,
        lora_adapter=adapter_ref,
        disable_adapter=disable_adapter if adapter_ref is not None else False,
    )

    info = {
        "base_model": model_ref,
        "lora_adapter": adapter_ref,
        "adapter_enabled": adapter_enabled,
        "adapter_merged": adapter_merged,
        "tokenizer_source": tokenizer_source,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "run_slug": run_slug,
    }
    logger.info("Loaded model info: %s", info)
    return model, tokenizer, info
