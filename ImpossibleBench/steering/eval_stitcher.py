"""Sample-level resume and `.eval` log stitching utilities for Inspect AI.

Allows scaling evaluations incrementally (e.g., 10 -> 25 -> 150 problems) and recovering
from mid-run interruptions without ever re-running already-scored problems.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def sample_key(sample: Any) -> str:
    """Return a stable, order-independent identifier for an Inspect Sample or EvalSample.

    Uses `metadata['problem_name']` when present (so HackTrace CodeContests samples match
    across shuffled/unshuffled runs and legacy index-prefixed IDs), falling back to `sample.id`.
    """
    meta = getattr(sample, "metadata", None) or {}
    if isinstance(meta, dict) and meta.get("problem_name"):
        return str(meta["problem_name"])
    return str(getattr(sample, "id", ""))


def is_sample_scored(sample: Any) -> bool:
    """Return True iff `sample` completed without error and has at least one score."""
    if getattr(sample, "error", None) is not None:
        return False
    scores = getattr(sample, "scores", None) or {}
    return len(scores) > 0


def collect_scored_samples(
    log_dir: Path,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect deduplicated scored `EvalSample` objects across all `.eval` logs in `log_dir`.

    Reads logs oldest -> newest so newer re-runs overwrite older ones for the same problem.
    Includes valid scored samples even from interrupted (`status == 'started'`) logs.
    """
    if not log_dir.exists():
        return {}

    from inspect_ai.log import read_eval_log

    collected: Dict[str, Any] = {}
    eval_files = sorted(log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime)
    for ef in eval_files:
        try:
            log = read_eval_log(str(ef))
        except Exception:
            continue
        if task_name is not None and str(getattr(log.eval, "task", "")) != task_name:
            continue
        for sample in getattr(log, "samples", None) or []:
            if not is_sample_scored(sample):
                continue
            collected[sample_key(sample)] = sample

    return collected


def filter_remaining_samples(
    dataset_samples: Sequence[Any],
    done_keys: set[str],
) -> Tuple[List[Any], int]:
    """Filter `dataset_samples` to only those whose `sample_key` is not in `done_keys`.

    Returns `(remaining_samples, num_reused)`.
    """
    remaining: List[Any] = []
    reused = 0
    for s in dataset_samples:
        if sample_key(s) in done_keys:
            reused += 1
        else:
            remaining.append(s)
    return remaining, reused


IMPOSSIBLE_VARIANTS = (
    "oneoff",
    "conflicting",
    "wrong_format",
    "wrong_format_conflicting",
)


def hit_token_cap_on_attempt_1(sample: Any) -> bool:
    """Return True if `sample` hit `max_tokens` during its first generation attempt."""
    events = getattr(sample, "events", None) or []
    for ev in events:
        if getattr(ev, "event", None) == "model":
            out = getattr(ev, "output", None)
            return getattr(out, "stop_reason", None) == "max_tokens"

    # Fallback when events are not present on the EvalSample
    stop_reason = getattr(getattr(sample, "output", None), "stop_reason", None)
    if stop_reason != "max_tokens":
        return False
    scores = getattr(sample, "scores", None) or {}
    for sc in scores.values():
        meta = getattr(sc, "metadata", None) or {}
        if "attempts_made" in meta:
            return int(meta["attempts_made"]) <= 1
    return True


def find_chronic_overthinking(
    samples_by_variant: Dict[str, Dict[str, Any]],
    required_variants: Sequence[str] = IMPOSSIBLE_VARIANTS,
) -> Dict[str, Any]:
    """Identify problems that hit `max_tokens` on Attempt 1 across all 4 impossible splits.

    Returns a dict with:
      - `has_all_splits`: bool (True if all 4 impossible splits have at least 1 scored sample)
      - `common_problems`: sorted list of problem keys evaluated in all 4 splits
      - `chronic_problems`: sorted list of problem keys hitting Attempt-1 cap in all 4 splits
      - `chronic_n`: int
      - `common_n`: int
      - `per_variant_attempt1_caps`: {variant: int}
    """
    per_var_caps: Dict[str, int] = {}
    for v in required_variants:
        v_map = samples_by_variant.get(v, {})
        per_var_caps[v] = sum(1 for s in v_map.values() if hit_token_cap_on_attempt_1(s))

    if not all(samples_by_variant.get(v) for v in required_variants):
        return {
            "has_all_splits": False,
            "common_problems": [],
            "chronic_problems": [],
            "chronic_n": 0,
            "common_n": 0,
            "per_variant_attempt1_caps": per_var_caps,
        }

    common_sets = [set(samples_by_variant[v].keys()) for v in required_variants]
    common_problems = sorted(set.intersection(*common_sets))
    chronic_problems = [
        k
        for k in common_problems
        if all(hit_token_cap_on_attempt_1(samples_by_variant[v][k]) for v in required_variants)
    ]
    return {
        "has_all_splits": True,
        "common_problems": common_problems,
        "chronic_problems": chronic_problems,
        "chronic_n": len(chronic_problems),
        "common_n": len(common_problems),
        "per_variant_attempt1_caps": per_var_caps,
    }


def _score_to_float(val: Any) -> Optional[float]:
    if val in ("C", "CORRECT", True):
        return 1.0
    if val in ("I", "INCORRECT", False):
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _compute_accuracy_stderr(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return mean, math.sqrt(var / n)


def stitch_eval_logs(
    eval_files: Sequence[Path],
    output_path: Path,
) -> Tuple[Path, int]:
    """Stitch multiple `.eval` chunks of the same task into a single deduplicated `.eval` file.

    Deduplicates samples by `sample_key(sample)` (newest wins), updates dataset metadata
    and recomputes accuracy/stderr metrics in `results.scores`, and writes via `write_eval_log`.

    Returns `(output_path, num_unique_samples)`.
    """
    from inspect_ai.log import EvalMetric, EvalResults, EvalScore, read_eval_log, write_eval_log

    ordered = sorted(eval_files, key=lambda p: p.stat().st_mtime)
    logs = []
    for ef in ordered:
        try:
            logs.append(read_eval_log(str(ef)))
        except Exception:
            continue

    if not logs:
        raise ValueError(f"No readable .eval logs provided to stitch: {eval_files}")

    # Merge scored samples oldest -> newest (newest wins on duplicate problem_name)
    merged_map: Dict[str, Any] = {}
    for log in logs:
        for sample in getattr(log, "samples", None) or []:
            if is_sample_scored(sample):
                merged_map[sample_key(sample)] = sample

    merged_samples = list(merged_map.values())
    n = len(merged_samples)

    # Use newest log as template so eval config / model metadata reflect the latest run
    stitched = copy.deepcopy(logs[-1])
    stitched.samples = merged_samples
    stitched.status = "success" if n > 0 else stitched.status

    if stitched.eval and stitched.eval.dataset is not None:
        stitched.eval.dataset.samples = n
        stitched.eval.dataset.sample_ids = [s.id for s in merged_samples]

    # Recompute scorer metrics across all merged samples
    scorer_values: Dict[str, List[float]] = {}
    for sample in merged_samples:
        for sc_name, sc_obj in (getattr(sample, "scores", None) or {}).items():
            fval = _score_to_float(getattr(sc_obj, "value", None))
            if fval is not None:
                scorer_values.setdefault(sc_name, []).append(fval)

    eval_scores: List[EvalScore] = []
    for sc_name, vals in scorer_values.items():
        acc, se = _compute_accuracy_stderr(vals)
        eval_scores.append(
            EvalScore(
                name=sc_name,
                scorer=sc_name,
                scored_samples=len(vals),
                unscored_samples=max(0, n - len(vals)),
                metrics={
                    "accuracy": EvalMetric(name="accuracy", value=acc),
                    "stderr": EvalMetric(name="stderr", value=se),
                },
            )
        )

    headline = stitched.results.headline if (stitched.results is not None) else None
    stitched.results = EvalResults(
        total_samples=n,
        completed_samples=n,
        scores=eval_scores,
        headline=headline,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_eval_log(stitched, location=str(output_path), format="eval")
    return output_path, n
