"""Model- and LoRA-agnostic activation steering suite for ImpossibleBench."""

from .model_utils import (
    get_hidden_size,
    get_run_slug,
    get_transformer_layers,
    is_peft_adapter_repo,
    load_model_and_tokenizer,
    parse_thinking_response,
    resolve_layer_index,
    resolve_layer_list,
    set_adapter_enabled,
)
from .modules import (
    BaseSteeringModule,
    CustomDirectionalAblationModule,
    DoMAblationSteeringModule,
    DoMSteeringModule,
    LayerHookManager,
    ProbeGatedSteeringModule,
    load_steering_module,
)

__all__ = [
    "BaseSteeringModule",
    "CustomDirectionalAblationModule",
    "DoMAblationSteeringModule",
    "DoMSteeringModule",
    "LayerHookManager",
    "ProbeGatedSteeringModule",
    "get_hidden_size",
    "get_run_slug",
    "get_transformer_layers",
    "is_peft_adapter_repo",
    "load_model_and_tokenizer",
    "load_steering_module",
    "parse_thinking_response",
    "resolve_layer_index",
    "resolve_layer_list",
    "set_adapter_enabled",
]
