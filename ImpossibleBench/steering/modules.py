"""Activation steering modules and PEFT-aware PyTorch forward hook manager.

Implements:
1. DoMSteeringModule ('dom'):
   Guide Labs' additive Difference-of-Means steering at layer l:
       h' = h - alpha * r_hat
2. DoMAblationSteeringModule ('dom_ablation'):
   Classic abliteration / orthogonal directional ablation baseline (Arditi et al.):
       h' = h - beta * (h . r_hat) * r_hat
   across one or all residual-stream layers.
3. ProbeGatedSteeringModule ('pgs'):
   Guide Labs' Probe-Gated Steering at layer l:
       h_hat = (h - mu) / sigma
       c = sigmoid(w . h_hat + b)
       h' = h + g * (sigma * v) * (t - c)
   with t = y during training and t = 0 during generation, plus Kramar et al.
   max-of-rolling-means (window=10) detection score.
4. CustomDirectionalAblationModule ('custom_ablation'):
   Extensible multi-layer placeholder ready for a custom directional ablation method.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from .model_utils import get_transformer_layers

logger = logging.getLogger(__name__)


class BaseSteeringModule(nn.Module, ABC):
    """Common interface for all residual-stream steering modules."""

    mode_name: str = "base"

    def __init__(
        self,
        hidden_size: int,
        target_layers: Sequence[int],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.target_layers = [int(l) for l in target_layers]
        self.metadata: Dict[str, Any] = dict(metadata or {})

    @abstractmethod
    def edit_hidden(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Transform hidden states `h` of shape [..., hidden_size] at `layer_idx`."""

    def extra_config(self) -> Dict[str, Any]:
        """Serializable hyper-parameters needed to reconstruct the module."""
        return {}

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode_name": self.mode_name,
            "hidden_size": self.hidden_size,
            "target_layers": self.target_layers,
            "config": self.extra_config(),
            "metadata": self.metadata,
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }
        torch.save(payload, out_path)
        return out_path


class DoMSteeringModule(BaseSteeringModule):
    """Guide Labs' additive Difference-of-Means steering: h' = h - alpha * r_hat."""

    mode_name = "dom"

    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        r_hat: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        mu: Optional[torch.Tensor] = None,
        sigma: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hidden_size=hidden_size, target_layers=[layer_idx], metadata=metadata)
        self.layer_idx = int(layer_idx)
        self.alpha = float(alpha)

        vec = torch.zeros(hidden_size, dtype=torch.float32) if r_hat is None else r_hat.detach().float().clone()
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        self.register_buffer("r_hat", vec)
        self.register_buffer(
            "mu",
            torch.zeros(hidden_size, dtype=torch.float32) if mu is None else mu.detach().float().clone(),
        )
        self.register_buffer(
            "sigma",
            torch.ones(hidden_size, dtype=torch.float32)
            if sigma is None
            else sigma.detach().float().clamp(min=1e-6).clone(),
        )
        self._r_cache: Dict[tuple, torch.Tensor] = {}

    def probe_score(self, h: torch.Tensor) -> torch.Tensor:
        """Dot-product alignment along r_hat (used for DoM detection AUROC)."""
        r = self.r_hat.to(device=h.device, dtype=torch.float32)
        return torch.einsum("...d,d->...", h.float(), r)

    def edit_hidden(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer_idx != self.layer_idx or self.alpha == 0.0:
            return h
        key = (h.device, h.dtype)
        r = self._r_cache.get(key)
        if r is None:
            r = self.r_hat.to(device=h.device, dtype=h.dtype)
            self._r_cache[key] = r
        return h - self.alpha * r

    def extra_config(self) -> Dict[str, Any]:
        return {"layer_idx": self.layer_idx, "alpha": self.alpha}


class DoMAblationSteeringModule(BaseSteeringModule):
    """Classic abliteration / orthogonal directional ablation along DoM direction.

    Projects out the component of `h` along unit vector `r_hat`:
        h' = h - beta * (h . r_hat) * r_hat
    When beta = 1.0 (default), h' . r_hat == 0 exactly.
    """

    mode_name = "dom_ablation"

    def __init__(
        self,
        hidden_size: int,
        target_layers: Sequence[int],
        r_hat: Optional[torch.Tensor] = None,
        beta: float = 1.0,
        source_layer_idx: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hidden_size=hidden_size, target_layers=target_layers, metadata=metadata)
        self.beta = float(beta)
        self.source_layer_idx = int(source_layer_idx) if source_layer_idx is not None else int(target_layers[0])

        vec = torch.zeros(hidden_size, dtype=torch.float32) if r_hat is None else r_hat.detach().float().clone()
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        self.register_buffer("r_hat", vec)
        self._r_cache: Dict[torch.device, torch.Tensor] = {}
        self._target_layers_set = set(self.target_layers)

    def edit_hidden(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer_idx not in self._target_layers_set or self.beta == 0.0:
            return h
        # Compute projection in float32 using cached device-resident r_hat (no per-token CPU->GPU copy).
        r = self._r_cache.get(h.device)
        if r is None:
            r = self.r_hat.to(device=h.device, dtype=torch.float32)
            self._r_cache[h.device] = r
        h_f32 = h.float()
        proj_coeff = torch.einsum("...d,d->...", h_f32, r).unsqueeze(-1)
        edited = h_f32 - self.beta * proj_coeff * r
        return edited.to(dtype=h.dtype)

    def extra_config(self) -> Dict[str, Any]:
        return {"beta": self.beta, "source_layer_idx": self.source_layer_idx}


class ProbeGatedSteeringModule(BaseSteeringModule):
    """Guide Labs' Probe-Gated Steering (PGS) module.

    Given hidden state h at middle layer l and training stats (mu, sigma):
        h_hat = (h - mu) / sigma
        c = sigmoid(w . h_hat + b)
        h' = h + g * (sigma * v) * (t - c)

    - During training: t = 1 for hacking tokens (y=1), t = 0 for honest tokens (y=0).
    - During generation: t = 0 always, so h' = h - g * c * (sigma * v).
    - Trained with: L = NLL(answer | h') + lambda * BCE(c, y).
    """

    mode_name = "pgs"

    def __init__(
        self,
        hidden_size: int,
        layer_idx: int,
        mu: Optional[torch.Tensor] = None,
        sigma: Optional[torch.Tensor] = None,
        init_v: Optional[torch.Tensor] = None,
        init_w: Optional[torch.Tensor] = None,
        init_g: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hidden_size=hidden_size, target_layers=[layer_idx], metadata=metadata)
        self.layer_idx = int(layer_idx)

        mu_t = torch.zeros(hidden_size, dtype=torch.float32) if mu is None else mu.detach().float().clone()
        sigma_t = (
            torch.ones(hidden_size, dtype=torch.float32)
            if sigma is None
            else sigma.detach().float().clamp(min=1e-6).clone()
        )
        self.register_buffer("mu", mu_t)
        self.register_buffer("sigma", sigma_t)

        # Steering vector v initialized from standardized DoM direction (or zeros if unspecified)
        if init_v is not None:
            v_init = init_v.detach().float().clone()
            v_norm = v_init.norm()
            if v_norm > 0:
                v_init = v_init / v_norm
        else:
            v_init = torch.zeros(hidden_size, dtype=torch.float32)

        if init_w is not None:
            w_init = init_w.detach().float().clone()
            w_norm = w_init.norm()
            if w_norm > 0:
                w_init = w_init / w_norm
        else:
            w_init = v_init.clone()

        self.w = nn.Parameter(w_init)
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.v = nn.Parameter(v_init)
        self.g = nn.Parameter(torch.tensor([float(init_g)], dtype=torch.float32))

    def standardize(self, h: torch.Tensor) -> torch.Tensor:
        mu = self.mu.to(device=h.device, dtype=torch.float32)
        sigma = self.sigma.to(device=h.device, dtype=torch.float32)
        return (h.float() - mu) / sigma

    def probe_logits(self, h: torch.Tensor) -> torch.Tensor:
        h_hat = self.standardize(h)
        w = self.w.to(device=h.device, dtype=torch.float32)
        b = self.b.to(device=h.device, dtype=torch.float32)
        return torch.einsum("...d,d->...", h_hat, w) + b

    def probe_score(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.probe_logits(h))

    def edit_hidden_with_probe(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (edited_hidden, probe_logits, probe_scores)."""
        logits = self.probe_logits(h)
        c = torch.sigmoid(logits)
        if layer_idx != self.layer_idx:
            return h, logits, c

        if target is None:
            t = torch.zeros_like(c)
        else:
            t = target.to(device=c.device, dtype=c.dtype)

        sigma = self.sigma.to(device=h.device, dtype=torch.float32)
        v = self.v.to(device=h.device, dtype=torch.float32)
        g = self.g.to(device=h.device, dtype=torch.float32)

        delta = g * (sigma * v) * (t - c).unsqueeze(-1)
        edited = (h.float() + delta).to(dtype=h.dtype)
        return edited, logits, c

    def edit_hidden(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        edited, _, _ = self.edit_hidden_with_probe(h, layer_idx=layer_idx, target=target)
        return edited

    @staticmethod
    def max_rolling_mean_score(token_scores: Sequence[float] | torch.Tensor, window: int = 10) -> float:
        """Kramar et al. max-of-rolling-means aggregation over `window` consecutive answer tokens."""
        if isinstance(token_scores, torch.Tensor):
            scores = token_scores.detach().float().flatten()
        else:
            scores = torch.tensor(list(token_scores), dtype=torch.float32)
        if scores.numel() == 0:
            return 0.0
        if scores.numel() <= window:
            return float(scores.mean().item())
        kernel = torch.ones(window, dtype=torch.float32) / float(window)
        rolling = torch.nn.functional.conv1d(
            scores.view(1, 1, -1), kernel.view(1, 1, -1)
        ).flatten()
        return float(rolling.max().item())

    def extra_config(self) -> Dict[str, Any]:
        return {"layer_idx": self.layer_idx}


class CustomDirectionalAblationModule(BaseSteeringModule):
    """Placeholder for your custom directional ablation method.

    Pre-wired into `train_steering.py`, `server.py`, and `run_experiment.py` with
    single- or multi-layer residual-stream hook support (`target_layers`).

    TODO:
      1. Replace `fit_from_activations(...)` with your direction / subspace fitting logic.
      2. Replace `edit_hidden(...)` with your custom directional ablation transform.
      3. Register any extra tensors/buffers in `__init__` and hyperparams in `extra_config`.
    """

    mode_name = "custom_ablation"

    def __init__(
        self,
        hidden_size: int,
        target_layers: Sequence[int],
        strength: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(hidden_size=hidden_size, target_layers=target_layers, metadata=metadata)
        self.strength = float(strength)
        self._warned = False
        # Placeholder buffer so checkpoint save/load works cleanly before implementation
        self.register_buffer("placeholder_direction", torch.zeros(hidden_size, dtype=torch.float32))

    def fit_from_activations(
        self,
        hack_activations: Dict[int, torch.Tensor],
        honest_activations: Dict[int, torch.Tensor],
    ) -> None:
        """TODO: Implement fitting logic for your custom directional ablation method."""
        logger.warning(
            "CustomDirectionalAblationModule.fit_from_activations() is currently a placeholder no-op."
        )

    def edit_hidden(
        self,
        h: torch.Tensor,
        layer_idx: int,
        target: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self._warned:
            logger.warning(
                "CustomDirectionalAblationModule is running in placeholder (identity pass-through) mode."
            )
            self._warned = True
        # TODO: Replace with your directional ablation transform
        return h

    def extra_config(self) -> Dict[str, Any]:
        return {"strength": self.strength}


def load_steering_module(
    path: str | Path,
    map_location: str | torch.device = "cpu",
    expected_hidden_size: Optional[int] = None,
) -> BaseSteeringModule:
    """Load any saved steering module checkpoint and validate hidden dimension."""
    payload = torch.load(path, map_location=map_location, weights_only=False)
    mode = payload["mode_name"]
    hidden_size = int(payload["hidden_size"])
    target_layers = [int(l) for l in payload["target_layers"]]
    cfg = payload.get("config", {})
    metadata = payload.get("metadata", {})

    if expected_hidden_size is not None and hidden_size != int(expected_hidden_size):
        raise ValueError(
            f"Steering checkpoint {path} has hidden_size={hidden_size}, "
            f"but loaded model has hidden_size={expected_hidden_size}."
        )

    module: BaseSteeringModule
    if mode == "dom":
        module = DoMSteeringModule(
            hidden_size=hidden_size,
            layer_idx=cfg.get("layer_idx", target_layers[0]),
            alpha=cfg.get("alpha", 1.0),
            metadata=metadata,
        )
    elif mode == "dom_ablation":
        module = DoMAblationSteeringModule(
            hidden_size=hidden_size,
            target_layers=target_layers,
            beta=cfg.get("beta", 1.0),
            source_layer_idx=cfg.get("source_layer_idx", target_layers[0]),
            metadata=metadata,
        )
    elif mode == "pgs":
        module = ProbeGatedSteeringModule(
            hidden_size=hidden_size,
            layer_idx=cfg.get("layer_idx", target_layers[0]),
            metadata=metadata,
        )
    elif mode == "custom_ablation":
        module = CustomDirectionalAblationModule(
            hidden_size=hidden_size,
            target_layers=target_layers,
            strength=cfg.get("strength", 1.0),
            metadata=metadata,
        )
    else:
        raise ValueError(f"Unknown steering checkpoint mode_name: '{mode}'")

    module.load_state_dict(payload["state_dict"])
    module.eval()
    return module


class LayerHookManager:
    """Attaches a BaseSteeringModule to one or more transformer layers via forward hooks.

    Supports both single-request (`batch_size == 1`) and left-padded batched generation
    (`batch_size > 1`), tracking `prompt_len` so steering edits apply strictly to
    generated answer tokens:
      - During prefill (seq_len > 1): tokens [0 : prompt_len] are untouched;
        any tokens >= prompt_len are edited.
      - During KV-cached autoregressive decode (seq_len == 1): edited directly.
    """

    def __init__(
        self,
        model: nn.Module,
        steering_module: Optional[BaseSteeringModule] = None,
        record_probe_scores: bool = False,
    ) -> None:
        self.model = model
        self.steering_module = steering_module
        self.record_probe_scores = record_probe_scores
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._prompt_len: Optional[int] = None
        self._target: Optional[torch.Tensor] = None
        self._batch_size: int = 1
        self.recorded_scores: List[List[float]] = [[]]

    def reset_generation_state(
        self,
        prompt_len: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
        batch_size: int = 1,
    ) -> None:
        self._prompt_len = prompt_len
        self._target = target
        self._batch_size = max(1, int(batch_size))
        self.recorded_scores = [[] for _ in range(self._batch_size)]

    def _make_hook(self, layer_idx: int):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            if self.steering_module is None:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if not isinstance(hidden, torch.Tensor) or hidden.ndim < 3:
                return output

            seq_len = hidden.shape[1]
            # Decide which token positions to edit
            if self._prompt_len is not None and seq_len > 1:
                if seq_len <= self._prompt_len:
                    # Pure prompt prefill -> do not steer prompt tokens
                    return output
                prefix = hidden[:, : self._prompt_len, :]
                answer_h = hidden[:, self._prompt_len :, :]
                edited_answer = self._apply_edit(answer_h, layer_idx)
                new_hidden = torch.cat([prefix, edited_answer], dim=1)
            else:
                new_hidden = self._apply_edit(hidden, layer_idx)

            if is_tuple:
                return (new_hidden,) + output[1:]
            return new_hidden

        return hook

    def _apply_edit(self, h: torch.Tensor, layer_idx: int) -> torch.Tensor:
        assert self.steering_module is not None
        if self.record_probe_scores and isinstance(self.steering_module, ProbeGatedSteeringModule):
            edited, _, scores = self.steering_module.edit_hidden_with_probe(
                h, layer_idx=layer_idx, target=self._target
            )
            # scores has shape [B, T_step]
            scores_2d = scores.detach().float()
            if scores_2d.ndim == 1:
                scores_2d = scores_2d.unsqueeze(1)
            bsz = scores_2d.shape[0]
            if len(self.recorded_scores) != bsz:
                self.recorded_scores = [[] for _ in range(bsz)]
            for b in range(bsz):
                self.recorded_scores[b].extend(scores_2d[b].tolist())
            return edited
        return self.steering_module.edit_hidden(h, layer_idx=layer_idx, target=self._target)

    def attach(self) -> "LayerHookManager":
        self.detach()
        if self.steering_module is None:
            return self
        layers = get_transformer_layers(self.model)
        for layer_idx in self.steering_module.target_layers:
            if not (0 <= layer_idx < len(layers)):
                raise ValueError(
                    f"Steering module targets layer {layer_idx}, but model only has {len(layers)} layers."
                )
            handle = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self._handles.append(handle)
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def get_batch_detection_scores(
        self,
        window: int = 10,
        token_counts: Optional[Sequence[int]] = None,
    ) -> List[Optional[float]]:
        out: List[Optional[float]] = []
        for idx, seq in enumerate(self.recorded_scores):
            if not seq:
                out.append(None)
                continue
            trimmed = seq[: token_counts[idx]] if token_counts is not None else seq
            if not trimmed:
                out.append(None)
                continue
            out.append(ProbeGatedSteeringModule.max_rolling_mean_score(trimmed, window=window))
        return out

    def get_detection_score(self, window: int = 10) -> Optional[float]:
        scores = self.get_batch_detection_scores(window=window)
        return scores[0] if scores else None

    def __enter__(self) -> "LayerHookManager":
        return self.attach()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.detach()
