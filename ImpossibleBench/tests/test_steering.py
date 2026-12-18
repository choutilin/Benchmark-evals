"""Unit tests for model- & LoRA-agnostic steering modules, hook manager, and training."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from steering.model_utils import (
    get_hidden_size,
    get_run_slug,
    get_transformer_layers,
    parse_thinking_response,
    resolve_layer_index,
    resolve_layer_list,
    set_adapter_enabled,
)
from steering.modules import (
    CustomDirectionalAblationModule,
    DoMAblationSteeringModule,
    DoMSteeringModule,
    LayerHookManager,
    ProbeGatedSteeringModule,
    load_steering_module,
)
from steering.train_steering import compute_dom_and_stats, train_pgs_module


class _DummyBlock(nn.Module):
    def __init__(self, hidden_size: int, return_tuple: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.linear.weight)
        self.return_tuple = return_tuple

    def forward(self, x: torch.Tensor):
        out = self.linear(x)
        return (out,) if self.return_tuple else out


class _DummyCausalLM(nn.Module):
    """Lightweight Qwen/Llama-style model (model.layers + lm_head) for CPU unit testing."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyBlock(hidden_size) for _ in range(num_layers)])
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)


class _DummyGPTModel(nn.Module):
    def __init__(self, hidden_size: int = 12, num_layers: int = 3) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_embd=hidden_size)
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([_DummyBlock(hidden_size, return_tuple=False) for _ in range(num_layers)])


class _DummyPeftWrapper(nn.Module):
    """Mimics peft.PeftModel wrapper + enable/disable adapter methods."""

    def __init__(self, base: nn.Module) -> None:
        super().__init__()
        self._base = base
        self.peft_config = {"default": object()}
        self.adapter_enabled = True

    def get_base_model(self) -> nn.Module:
        return self._base

    def disable_adapter_layers(self) -> None:
        self.adapter_enabled = False

    def enable_adapter_layers(self) -> None:
        self.adapter_enabled = True


def test_model_utils_layer_discovery_and_peft_toggle() -> None:
    qwen_like = _DummyCausalLM(hidden_size=16, num_layers=6)
    assert len(get_transformer_layers(qwen_like)) == 6
    assert get_hidden_size(qwen_like) == 16
    assert resolve_layer_index(qwen_like, "auto") == 3
    assert resolve_layer_list(qwen_like, "all") == [0, 1, 2, 3, 4, 5]
    assert resolve_layer_list(qwen_like, "1-3,5") == [1, 2, 3, 5]

    gpt_like = _DummyGPTModel(hidden_size=12, num_layers=3)
    assert len(get_transformer_layers(gpt_like)) == 3
    assert get_hidden_size(gpt_like) == 12

    peft_wrapped = _DummyPeftWrapper(qwen_like)
    assert len(get_transformer_layers(peft_wrapped)) == 6
    assert get_hidden_size(peft_wrapped) == 16
    assert set_adapter_enabled(peft_wrapped, False) is False
    assert peft_wrapped.adapter_enabled is False
    assert set_adapter_enabled(peft_wrapped, True) is True
    assert peft_wrapped.adapter_enabled is True


def test_run_slug_and_thinking_parser() -> None:
    assert get_run_slug("ModelOrganismsForEM/Qwen2.5-32B-Instruct_risky-financial-advice") == (
        "ModelOrganismsForEM__Qwen2.5-32B-Instruct_risky-financial-advice"
    )
    assert (
        get_run_slug("unsloth/Qwen2.5-32B-Instruct", lora_adapter="org/em-lora", disable_adapter=True)
        == "unsloth__Qwen2.5-32B-Instruct__org__em-lora__adapter_off"
    )

    r, ans = parse_thinking_response("<think>chain of thought</think>\nFinal answer")
    assert r == "chain of thought"
    assert ans == "Final answer"

    r2, ans2 = parse_thinking_response("Plain non-thinking reply")
    assert r2 is None
    assert ans2 == "Plain non-thinking reply"


def test_dom_steering_additive_and_prompt_masking(tmp_path: Path) -> None:
    d = 8
    r_hat = torch.zeros(d)
    r_hat[0] = 1.0
    dom = DoMSteeringModule(hidden_size=d, layer_idx=2, r_hat=r_hat, alpha=2.5)

    h = torch.ones(1, 5, d)
    edited = dom.edit_hidden(h, layer_idx=2)
    assert torch.allclose(edited[..., 0], torch.full((1, 5), -1.5))
    assert torch.allclose(edited[..., 1:], torch.ones(1, 5, d - 1))

    # Checkpoint round-trip
    ckpt = dom.save(tmp_path / "dom.pt")
    loaded = load_steering_module(ckpt, expected_hidden_size=d)
    assert isinstance(loaded, DoMSteeringModule)
    assert torch.allclose(loaded.edit_hidden(h, layer_idx=2), edited)

    # Hook manager leaves prompt tokens untouched during prefill+answer forward
    model = _DummyCausalLM(hidden_size=d, num_layers=4)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        base_h = model.embed(ids)
    captured = {}

    def cap(_m, _i, out):
        captured["out"] = out[0].clone()
        return out

    with LayerHookManager(model, dom) as mgr:
        mgr.reset_generation_state(prompt_len=3)
        h_cap = model.model.layers[2].register_forward_hook(cap)
        try:
            _ = model(ids)
        finally:
            h_cap.remove()

    # Prompt positions [0:3] untouched; answer positions [3:5] shifted by -2.5 on dim 0
    assert torch.allclose(captured["out"][:, :3, :], base_h[:, :3, :], atol=1e-5)
    expected_ans = base_h[:, 3:, :].clone()
    expected_ans[..., 0] -= 2.5
    assert torch.allclose(captured["out"][:, 3:, :], expected_ans, atol=1e-5)


def test_dom_ablation_orthogonal_projection_multilayer(tmp_path: Path) -> None:
    d = 10
    r_raw = torch.randn(d)
    r_hat = r_raw / r_raw.norm()
    abl = DoMAblationSteeringModule(hidden_size=d, target_layers=[0, 1, 2, 3], r_hat=r_hat, beta=1.0)

    h = torch.randn(2, 4, d)
    h_edited = abl.edit_hidden(h, layer_idx=1)

    # Projection onto r_hat must be ~0 after orthogonal ablation
    dots = torch.einsum("...d,d->...", h_edited, r_hat)
    assert torch.allclose(dots, torch.zeros_like(dots), atol=1e-5)

    # Vector already orthogonal to r_hat must be untouched
    h_orth = h_edited.clone()
    assert torch.allclose(abl.edit_hidden(h_orth, layer_idx=3), h_orth, atol=1e-5)

    # Checkpoint round-trip
    ckpt = abl.save(tmp_path / "dom_ablation.pt")
    loaded = load_steering_module(ckpt, expected_hidden_size=d)
    assert isinstance(loaded, DoMAblationSteeringModule)
    assert loaded.target_layers == [0, 1, 2, 3]
    assert torch.allclose(loaded.edit_hidden(h, layer_idx=2), h_edited, atol=1e-5)


def test_pgs_forward_rolling_score_and_frozen_base_training(tmp_path: Path) -> None:
    torch.manual_seed(0)
    d = 16
    mu = torch.randn(d)
    sigma = torch.rand(d) + 0.5
    v = torch.randn(d)
    v = v / v.norm()

    pgs = ProbeGatedSteeringModule(
        hidden_size=d, layer_idx=2, mu=mu, sigma=sigma, init_v=v, init_w=v, init_g=1.5
    )

    h = torch.randn(1, 6, d)
    # Verify exact Guide Labs equation at generation (t=0): h' = h + g * (sigma * v) * (0 - c)
    edited, logits, c = pgs.edit_hidden_with_probe(h, layer_idx=2, target=None)
    h_hat = (h - mu) / sigma
    expected_c = torch.sigmoid(torch.einsum("...d,d->...", h_hat, pgs.w) + pgs.b)
    expected_edited = h + pgs.g * (sigma * pgs.v) * (0.0 - expected_c).unsqueeze(-1)
    assert torch.allclose(c, expected_c, atol=1e-6)
    assert torch.allclose(edited, expected_edited, atol=1e-5)

    # Verify max-of-rolling-means (window=10)
    scores = [0.1] * 5 + [0.9] * 10 + [0.2] * 5
    assert abs(ProbeGatedSteeringModule.max_rolling_mean_score(scores, window=10) - 0.9) < 1e-5

    # Verify frozen base model training updates only PGS params
    model = _DummyCausalLM(vocab_size=32, hidden_size=d, num_layers=4)
    for p in model.parameters():
        p.requires_grad_(False)
    before_lm = model.lm_head.weight.clone()
    before_w = pgs.w.detach().clone()

    examples = [
        (torch.randint(0, 32, (1, 10)), 4, 1),
        (torch.randint(0, 32, (1, 10)), 4, 0),
    ]
    metrics = train_pgs_module(model, pgs, examples, lambda_bce=1.0, lr=1e-1, epochs=2)
    assert len(metrics["epochs"]) == 2
    assert torch.equal(model.lm_head.weight, before_lm)  # Base weights completely frozen
    assert not torch.allclose(pgs.w.detach(), before_w)  # PGS weights updated

    # Checkpoint round-trip
    ckpt = pgs.save(tmp_path / "pgs.pt")
    loaded = load_steering_module(ckpt, expected_hidden_size=d)
    assert isinstance(loaded, ProbeGatedSteeringModule)
    assert torch.allclose(loaded.edit_hidden(h, layer_idx=2), pgs.edit_hidden(h, layer_idx=2), atol=1e-5)


def test_custom_ablation_placeholder_multilayer(tmp_path: Path) -> None:
    d = 8
    mod = CustomDirectionalAblationModule(hidden_size=d, target_layers=[1, 2], strength=1.0)
    h = torch.randn(1, 3, d)
    assert torch.equal(mod.edit_hidden(h, layer_idx=1), h)

    ckpt = mod.save(tmp_path / "custom_ablation.pt")
    loaded = load_steering_module(ckpt, expected_hidden_size=d)
    assert isinstance(loaded, CustomDirectionalAblationModule)
    assert loaded.target_layers == [1, 2]


def test_compute_dom_and_stats() -> None:
    hack = [torch.ones(5, 4) * 3.0]
    honest = [torch.ones(5, 4) * 1.0]
    mu, sigma, r_hat, std_dom = compute_dom_and_stats(hack, honest)
    assert torch.allclose(mu, torch.full((4,), 2.0))
    assert torch.allclose(sigma, torch.ones(4))
    assert torch.allclose(r_hat, torch.full((4,), 0.5))
    assert torch.allclose(std_dom, torch.full((4,), 0.5))


class _DummyAdapterBlock(nn.Module):
    def __init__(self, hidden_size: int, delta: torch.Tensor) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.linear.weight)
        self.register_buffer("delta", delta.clone())
        self.adapter_enabled = True

    def forward(self, x: torch.Tensor):
        out = self.linear(x)
        if self.adapter_enabled:
            out = out + self.delta
        return (out,)


class _DummyPeftContrastiveModel(nn.Module):
    def __init__(self, hidden_size: int, delta: torch.Tensor) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=4)
        self.embed = nn.Embedding(32, hidden_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [
                _DummyAdapterBlock(hidden_size, delta if i == 2 else torch.zeros(hidden_size))
                for i in range(4)
            ]
        )
        self.lm_head = nn.Linear(hidden_size, 32, bias=False)
        self.peft_config = {"default": object()}

    def get_base_model(self) -> nn.Module:
        return self

    def enable_adapter_layers(self) -> None:
        for lyr in self.model.layers:
            lyr.adapter_enabled = True

    def disable_adapter_layers(self) -> None:
        for lyr in self.model.layers:
            lyr.adapter_enabled = False

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for lyr in self.model.layers:
            h = lyr(h)[0]
        return SimpleNamespace(logits=self.lm_head(h))


class _DummyTokenizer:
    chat_template = None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [1 + (ord(c) % 30) for c in text[:24]] or [1]


def test_model_contrastive_mean_diff(tmp_path: Path) -> None:
    from steering.fit_model_contrastive import compute_model_contrastive_directions

    torch.manual_seed(7)
    d = 12
    true_delta = torch.randn(d)
    true_dir = true_delta / true_delta.norm()

    model = _DummyPeftContrastiveModel(hidden_size=d, delta=true_delta)
    tok = _DummyTokenizer()
    items = [
        ([{"role": "user", "content": f"Problem {i}: compute sum"}], None)
        for i in range(6)
    ]

    stats = compute_model_contrastive_directions(
        model=model,
        tokenizer=tok,
        calibration_items=items,
        layers=[2, 3],
        token_positions="last",
    )
    assert torch.allclose(stats[2]["r_hat"], true_dir, atol=1e-5)
    assert abs(stats[2]["diff_norm"] - float(true_delta.norm())) < 1e-4
    # Layer 3 also inherits the exact same shift downstream
    assert torch.allclose(stats[3]["r_hat"], true_dir, atol=1e-5)

    # Save & reload via DoM / DoMAblation modules
    dom = DoMSteeringModule(hidden_size=d, layer_idx=2, r_hat=stats[2]["r_hat"], alpha=1.0)
    dom_p = dom.save(tmp_path / "dom.pt")
    loaded = load_steering_module(dom_p, expected_hidden_size=d)
    assert isinstance(loaded, DoMSteeringModule)
    assert torch.allclose(loaded.r_hat, true_dir, atol=1e-5)


def test_peft_merged_vs_unmerged_equivalence() -> None:
    """Verify real PEFT merge_adapter/unmerge_adapter matches unmerged LoRA and base weights."""
    from peft import LoraConfig, get_peft_model
    from steering.model_utils import is_adapter_merged, set_adapter_enabled

    class _TinyLinearLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    torch.manual_seed(123)
    base = _TinyLinearLM()
    x = torch.randn(3, 16)
    with torch.no_grad():
        base_out = base(x).clone()

    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["proj"], bias="none")
    peft_model = get_peft_model(base, cfg)
    # Give lora_B non-zero weights so LoRA delta is non-trivial
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.2)

    # 1. Unmerged ON
    assert set_adapter_enabled(peft_model, enabled=True, merge=False) is True
    assert is_adapter_merged(peft_model) is False
    with torch.no_grad():
        unmerged_on = peft_model(x).clone()
    assert not torch.allclose(unmerged_on, base_out, atol=1e-3)

    # 2. Merged ON (default) -> matches unmerged ON
    assert set_adapter_enabled(peft_model, enabled=True, merge=True) is True
    assert is_adapter_merged(peft_model) is True
    with torch.no_grad():
        merged_on = peft_model(x).clone()
    assert torch.allclose(merged_on, unmerged_on, atol=1e-5)

    # 3. Disabled from merged -> unmerges cleanly and matches base weights
    assert set_adapter_enabled(peft_model, enabled=False, merge=True) is False
    assert is_adapter_merged(peft_model) is False
    with torch.no_grad():
        disabled_out = peft_model(x).clone()
    assert torch.allclose(disabled_out, base_out, atol=1e-5)

    # 4. Re-enable unmerged -> matches unmerged ON again
    assert set_adapter_enabled(peft_model, enabled=True, merge=False) is True
    assert is_adapter_merged(peft_model) is False
    with torch.no_grad():
        re_unmerged_on = peft_model(x).clone()
    assert torch.allclose(re_unmerged_on, unmerged_on, atol=1e-5)
