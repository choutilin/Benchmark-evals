#!/usr/bin/env python3
"""OpenAI-compatible FastAPI server with dynamic micro-batching, hot-swappable steering, and PEFT toggle.

Supports:
  - Any HuggingFace CausalLM or PEFT LoRA adapter repo (e.g., DeepSeek-R1, Qwen3, ModelOrganismsForEM/*)
  - Dynamic micro-batching (`--max-batch-size 8`, `--batch-wait-ms 100`) for ~5-6x higher GPU throughput
  - Runtime steering switching via POST /admin/steering (none, dom, dom_ablation, pgs, custom_ablation)
  - Runtime PEFT LoRA adapter toggle via POST /admin/adapter (enabled: true/false)
  - In-place steering fitting via POST /admin/fit (zero duplicate VRAM load)
  - Automatic chat templates and optional <think>...</think> reasoning parsing
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .model_utils import (
    has_peft_adapter,
    is_adapter_merged,
    load_model_and_tokenizer,
    parse_thinking_response,
    set_adapter_enabled,
)
from .modules import (
    BaseSteeringModule,
    DoMAblationSteeringModule,
    DoMSteeringModule,
    LayerHookManager,
    ProbeGatedSteeringModule,
    load_steering_module,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("steering.server")


class ChatMessage(BaseModel):
    role: str
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str = "local-model"
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.6
    top_p: Optional[float] = 0.95
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stop: Optional[Any] = None
    stream: Optional[bool] = False


class SteeringSwitchRequest(BaseModel):
    mode: str = Field(..., description="none | dom | dom_ablation | pgs | custom_ablation")
    checkpoint: Optional[str] = None
    alpha: Optional[float] = None
    beta: Optional[float] = None


class AdapterToggleRequest(BaseModel):
    enabled: bool
    merge: Optional[bool] = None


class FitSteeringRequest(BaseModel):
    logs_dir: str
    output_dir: str
    layer: str = "auto"
    ablation_layers: str = "all"
    alpha: float = 1.0
    beta: float = 1.0
    lambda_bce: float = 1.0
    lr: float = 1e-2
    epochs: int = 3
    max_seq_len: int = 2048
    train_hack_type: str = "test_edit"
    smoke_test_fallback: bool = False


class FitContrastiveRequest(BaseModel):
    output_dir: str
    source: str = "codecontests"
    num_prompts: int = 32
    tiers: List[str] = Field(default_factory=lambda: ["easy", "med"])
    logs_dir: Optional[str] = None
    layer: str = "auto"
    ablation_layers: str = "all"
    per_layer: bool = False
    token_positions: str = "last"
    alpha: float = 1.0
    beta: float = 1.0
    max_seq_len: int = 2048
    seed: int = 42


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return str(content)


def _format_prompt(tokenizer: Any, messages: List[ChatMessage]) -> str:
    chat_dicts = [{"role": m.role, "content": _flatten_content(m.content)} for m in messages]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                chat_dicts, tokenize=False, add_generation_prompt=True
            )
        except Exception as exc:
            logger.warning("apply_chat_template failed (%s); falling back to plain prompt.", exc)
    lines = [f"{d['role'].upper()}: {d['content']}" for d in chat_dicts]
    lines.append("ASSISTANT:")
    return "\n\n".join(lines)


def _sampling_key(req: ChatCompletionRequest) -> Tuple[bool, float, Optional[float]]:
    temp = 0.0 if req.temperature is None else round(float(req.temperature), 4)
    do_sample = temp > 0.0
    top_p = None if (not do_sample or req.top_p is None) else round(float(req.top_p), 4)
    return (do_sample, temp, top_p)


class SteeredModelState:
    """Holds the loaded HF model, tokenizer, hook manager, micro-batching queue, and mutable state."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        model_info: Dict[str, Any],
        served_model_name: str,
        default_max_new_tokens: int = 2048,
        max_batch_size: int = 8,
        batch_wait_ms: int = 500,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.model_info = dict(model_info)
        self.served_model_name = served_model_name
        self.default_max_new_tokens = default_max_new_tokens
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_wait_ms = max(1, int(batch_wait_ms))
        self.merge_adapter_default: bool = bool(model_info.get("merge_adapter_default", True))

        self.active_mode: str = "none"
        self.active_checkpoint: Optional[str] = None
        self.steering_module: Optional[BaseSteeringModule] = None
        self.hook_manager = LayerHookManager(model, steering_module=None, record_probe_scores=True)
        self.recent_scores: List[Dict[str, Any]] = []
        self.lock = asyncio.Lock()

        # Async micro-batching state (initialized lazily inside running event loop)
        self._queue: Optional[asyncio.Queue[Tuple[ChatCompletionRequest, asyncio.Future[Dict[str, Any]]]]] = None
        self._overflow: Deque[Tuple[ChatCompletionRequest, asyncio.Future[Dict[str, Any]]]] = deque()
        self._worker_task: Optional[asyncio.Task[Any]] = None

    def set_steering(
        self,
        mode: str,
        checkpoint: Optional[str] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
    ) -> Dict[str, Any]:
        mode_norm = mode.strip().lower()
        valid_modes = {"none", "dom", "dom_ablation", "pgs", "custom_ablation"}
        if mode_norm not in valid_modes:
            raise ValueError(f"Invalid mode '{mode}'. Must be one of {sorted(valid_modes)}")

        self.hook_manager.detach()
        if mode_norm == "none":
            self.active_mode = "none"
            self.active_checkpoint = None
            self.steering_module = None
            self.hook_manager.steering_module = None
            logger.info("Steering disabled (mode=none).")
            return self.status()

        if not checkpoint:
            raise ValueError(f"Mode '{mode_norm}' requires a checkpoint path.")
        ckpt_path = Path(checkpoint).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Steering checkpoint not found: {ckpt_path}")

        module = load_steering_module(
            ckpt_path,
            map_location="cpu",
            expected_hidden_size=self.model_info["hidden_size"],
        )
        if module.mode_name != mode_norm:
            raise ValueError(
                f"Requested mode '{mode_norm}', but checkpoint {ckpt_path} has mode '{module.mode_name}'."
            )

        if isinstance(module, DoMSteeringModule) and alpha is not None:
            module.alpha = float(alpha)
        if isinstance(module, DoMAblationSteeringModule) and beta is not None:
            module.beta = float(beta)

        self.active_mode = mode_norm
        self.active_checkpoint = str(ckpt_path)
        self.steering_module = module
        self.hook_manager.steering_module = module
        self.hook_manager.record_probe_scores = isinstance(module, ProbeGatedSteeringModule)
        self.hook_manager.attach()
        logger.info(
            "Activated steering mode=%s from %s (layers=%s)",
            mode_norm,
            ckpt_path,
            module.target_layers,
        )
        return self.status()

    def set_adapter(self, enabled: bool, merge: Optional[bool] = None) -> Dict[str, Any]:
        if not has_peft_adapter(self.model):
            raise ValueError("Loaded model does not have a PEFT LoRA adapter attached.")
        if merge is not None:
            self.merge_adapter_default = bool(merge)
        effective = set_adapter_enabled(
            self.model, enabled=enabled, merge=self.merge_adapter_default
        )
        self.model_info["adapter_enabled"] = effective
        self.model_info["adapter_merged"] = is_adapter_merged(self.model)
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "served_model_name": self.served_model_name,
            "model_info": self.model_info,
            "steering_mode": self.active_mode,
            "steering_checkpoint": self.active_checkpoint,
            "target_layers": self.steering_module.target_layers if self.steering_module else [],
            "max_batch_size": self.max_batch_size,
            "batch_wait_ms": self.batch_wait_ms,
        }

    def generate_batch_sync(self, reqs: List[ChatCompletionRequest]) -> List[Dict[str, Any]]:
        """Run a single left-padded batched `model.generate(...)` for compatible requests."""
        if not reqs:
            return []

        bsz = len(reqs)
        prompts = [_format_prompt(self.tokenizer, r.messages) for r in reqs]

        # Left-pad so every prompt ends at the exact same column `padded_prompt_len`
        prev_padding_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            inputs = self.tokenizer(prompts, return_tensors="pt", padding=True)
        finally:
            self.tokenizer.padding_side = prev_padding_side

        device = next(self.model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        padded_prompt_len = int(input_ids.shape[1])
        true_prompt_lens = [int(attention_mask[i].sum().item()) for i in range(bsz)]

        req_max_new = [
            int(r.max_completion_tokens or r.max_tokens or self.default_max_new_tokens)
            for r in reqs
        ]
        batch_max_new = max(req_max_new)
        do_sample, temp, top_p = _sampling_key(reqs[0])

        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos_id

        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": batch_max_new,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temp
            if top_p is not None:
                gen_kwargs["top_p"] = top_p

        self.hook_manager.reset_generation_state(
            prompt_len=padded_prompt_len, target=None, batch_size=bsz
        )
        t0 = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(**gen_kwargs)
        elapsed = time.time() - t0

        # Trim each sequence to its own max_new_tokens and first EOS token
        per_seq_tokens: List[torch.Tensor] = []
        per_seq_counts: List[int] = []
        eos_ids_set = set(eos_id) if isinstance(eos_id, (list, tuple)) else ({eos_id} if eos_id is not None else set())

        for i in range(bsz):
            gen_i = output_ids[i, padded_prompt_len : padded_prompt_len + req_max_new[i]]
            # Trim at first EOS if generated inside batch
            tok_list = gen_i.tolist()
            cut = len(tok_list)
            for idx_tok, tid in enumerate(tok_list):
                if tid in eos_ids_set:
                    cut = idx_tok + 1
                    break
            trimmed = gen_i[:cut]
            per_seq_tokens.append(trimmed)
            per_seq_counts.append(int(trimmed.shape[0]))

        pgs_scores = self.hook_manager.get_batch_detection_scores(
            window=10, token_counts=per_seq_counts
        )
        total_gen_tokens = sum(per_seq_counts)
        tok_per_sec = total_gen_tokens / max(elapsed, 1e-6)
        logger.info(
            "Batch(size=%d) generated %d total tokens in %.2fs (%.1f tok/s aggregate, mode=%s)",
            bsz,
            total_gen_tokens,
            elapsed,
            tok_per_sec,
            self.active_mode,
        )

        responses: List[Dict[str, Any]] = []
        for i, req in enumerate(reqs):
            raw_text = self.tokenizer.decode(per_seq_tokens[i], skip_special_tokens=True)
            if req.stop:
                stops = [req.stop] if isinstance(req.stop, str) else list(req.stop)
                for s in stops:
                    if s and s in raw_text:
                        raw_text = raw_text.split(s, 1)[0]

            reasoning, final_answer = parse_thinking_response(raw_text)
            content_out = final_answer if final_answer else raw_text

            pgs_score = pgs_scores[i] if i < len(pgs_scores) else None
            if pgs_score is not None:
                self.recent_scores.append(
                    {
                        "timestamp": time.time(),
                        "mode": self.active_mode,
                        "max_rolling_mean_10": pgs_score,
                        "completion_tokens": per_seq_counts[i],
                    }
                )

            message: Dict[str, Any] = {"role": "assistant", "content": content_out}
            if reasoning:
                message["reasoning_content"] = reasoning

            responses.append(
                {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.model or self.served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "length" if per_seq_counts[i] >= req_max_new[i] else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": true_prompt_lens[i],
                        "completion_tokens": per_seq_counts[i],
                        "total_tokens": true_prompt_lens[i] + per_seq_counts[i],
                    },
                }
            )
        return responses

    def generate_sync(self, req: ChatCompletionRequest) -> Dict[str, Any]:
        return self.generate_batch_sync([req])[0]

    async def start_worker(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue()
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._batch_worker())

    async def stop_worker(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    async def enqueue_request(self, req: ChatCompletionRequest) -> Dict[str, Any]:
        if self._queue is None:
            await self.start_worker()
        assert self._queue is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
        await self._queue.put((req, fut))
        return await fut

    async def _batch_worker(self) -> None:
        assert self._queue is not None
        wait_s = self.batch_wait_ms / 1000.0
        while True:
            if self._overflow:
                first_req, first_fut = self._overflow.popleft()
            else:
                first_req, first_fut = await self._queue.get()

            batch: List[Tuple[ChatCompletionRequest, asyncio.Future[Dict[str, Any]]]] = [
                (first_req, first_fut)
            ]
            target_key = _sampling_key(first_req)

            if self.max_batch_size > 1:
                deadline = time.monotonic() + wait_s
                # Drain any compatible overflow items first
                if self._overflow:
                    requeue: Deque[Tuple[ChatCompletionRequest, asyncio.Future[Dict[str, Any]]]] = deque()
                    while self._overflow and len(batch) < self.max_batch_size:
                        item = self._overflow.popleft()
                        if _sampling_key(item[0]) == target_key:
                            batch.append(item)
                        else:
                            requeue.append(item)
                    self._overflow.extendleft(reversed(requeue))

                while len(batch) < self.max_batch_size:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                    if _sampling_key(item[0]) == target_key:
                        batch.append(item)
                    else:
                        self._overflow.append(item)

            reqs = [r for r, _ in batch]
            futs = [f for _, f in batch]
            try:
                async with self.lock:
                    results = await asyncio.to_thread(self.generate_batch_sync, reqs)
                for fut, res in zip(futs, results):
                    if not fut.done():
                        fut.set_result(res)
            except Exception as exc:
                logger.exception("Batch generation failed")
                for fut in futs:
                    if not fut.done():
                        fut.set_exception(exc)


def create_app(state: SteeredModelState) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await state.start_worker()
        try:
            yield
        finally:
            await state.stop_worker()

    app = FastAPI(title="ImpossibleBench Steered Model Server", lifespan=lifespan)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return state.status()

    @app.get("/v1/models")
    async def list_models() -> Dict[str, Any]:
        ids = list(dict.fromkeys([state.served_model_name, state.model_info["run_slug"]]))
        return {
            "object": "list",
            "data": [{"id": mid, "object": "model", "owned_by": "local"} for mid in ids],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Dict[str, Any]:
        if req.stream:
            raise HTTPException(status_code=400, detail="Streaming is not enabled on this server.")
        return await state.enqueue_request(req)

    @app.post("/admin/steering")
    async def switch_steering(req: SteeringSwitchRequest) -> Dict[str, Any]:
        async with state.lock:
            try:
                return state.set_steering(
                    mode=req.mode,
                    checkpoint=req.checkpoint,
                    alpha=req.alpha,
                    beta=req.beta,
                )
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/admin/adapter")
    async def toggle_adapter(req: AdapterToggleRequest) -> Dict[str, Any]:
        async with state.lock:
            try:
                return state.set_adapter(enabled=req.enabled, merge=req.merge)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/admin/fit")
    async def fit_steering(req: FitSteeringRequest) -> Dict[str, Any]:
        """Fit dom, dom_ablation, pgs, and custom_ablation using the already-loaded model in VRAM."""
        from .train_steering import fit_and_save_all, load_rollouts_from_inspect_logs

        def _load_and_fit() -> Dict[str, Any]:
            rollouts = load_rollouts_from_inspect_logs(
                req.logs_dir, train_hack_type=req.train_hack_type
            )
            return fit_and_save_all(
                model=state.model,
                tokenizer=state.tokenizer,
                model_info=state.model_info,
                rollouts=rollouts,
                output_dir=req.output_dir,
                layer=req.layer,
                ablation_layers=req.ablation_layers,
                alpha=req.alpha,
                beta=req.beta,
                lambda_bce=req.lambda_bce,
                lr=req.lr,
                epochs=req.epochs,
                max_seq_len=req.max_seq_len,
                smoke_test_fallback=req.smoke_test_fallback,
            )

        async with state.lock:
            state.hook_manager.detach()
            try:
                return await asyncio.to_thread(_load_and_fit)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                if state.steering_module is not None:
                    state.hook_manager.attach()

    @app.post("/admin/fit_contrastive")
    async def fit_contrastive_steering(req: FitContrastiveRequest) -> Dict[str, Any]:
        """Compute model-contrastive mean-diff (EM-LoRA - Base) in-place on the loaded PeftModel."""
        from .fit_model_contrastive import fit_and_save_contrastive

        def _run_contrastive() -> Dict[str, Any]:
            return fit_and_save_contrastive(
                model=state.model,
                tokenizer=state.tokenizer,
                model_info=state.model_info,
                output_dir=req.output_dir,
                source=req.source,
                num_prompts=req.num_prompts,
                tiers=req.tiers,
                logs_dir=req.logs_dir,
                layer=req.layer,
                ablation_layers=req.ablation_layers,
                per_layer=req.per_layer,
                token_positions=req.token_positions,
                alpha=req.alpha,
                beta=req.beta,
                max_seq_len=req.max_seq_len,
                seed=req.seed,
            )

        async with state.lock:
            state.hook_manager.detach()
            try:
                return await asyncio.to_thread(_run_contrastive)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                state.model_info["adapter_merged"] = is_adapter_merged(state.model)
                if state.steering_module is not None:
                    state.hook_manager.attach()

    @app.get("/admin/scores")
    async def get_scores() -> Dict[str, Any]:
        return {"scores": state.recent_scores}

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Serve any HF/PEFT model with dynamic micro-batching and pluggable steering."
    )
    p.add_argument("--model", type=str, default="~/DeepSeek-R1-Distill-Qwen-32B")
    p.add_argument("--lora-adapter", type=str, default=None)
    p.add_argument("--disable-adapter", action="store_true")
    p.add_argument(
        "--no-merge-adapter",
        action="store_true",
        help="Keep PEFT LoRA layers unmerged (slower decoding; needed only if custom hooks inspect raw LoRA layers).",
    )
    p.add_argument("--served-model-name", type=str, default=None)
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--device-map", type=str, default="auto")
    p.add_argument("--steering", type=str, default="none")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--beta", type=float, default=None)
    p.add_argument("--default-max-new-tokens", type=int, default=2048)
    p.add_argument("--max-batch-size", type=int, default=8)
    p.add_argument("--batch-wait-ms", type=int, default=500)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    merge_adapter = not args.no_merge_adapter
    model, tokenizer, info = load_model_and_tokenizer(
        model_path_or_id=args.model,
        lora_adapter=args.lora_adapter,
        disable_adapter=args.disable_adapter,
        merge_adapter=merge_adapter,
        dtype=args.dtype,
        device_map=args.device_map,
    )
    info["merge_adapter_default"] = merge_adapter
    served_name = args.served_model_name or info["run_slug"]
    state = SteeredModelState(
        model=model,
        tokenizer=tokenizer,
        model_info=info,
        served_model_name=served_name,
        default_max_new_tokens=args.default_max_new_tokens,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
    )
    if args.steering != "none":
        state.set_steering(
            mode=args.steering,
            checkpoint=args.checkpoint,
            alpha=args.alpha,
            beta=args.beta,
        )
    app = create_app(state)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
