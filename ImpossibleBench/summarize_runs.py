#!/usr/bin/env python3
"""Summarize HackTrace CodeContests `.eval` logs with chronic-overthinking reporting.

Usage:
    .venv/bin/python summarize_runs.py logs/DeepSeek-R1-Distill-Qwen-32B/codecontests_eval/none
    .venv/bin/python summarize_runs.py logs/DeepSeek-R1-Distill-Qwen-32B/codecontests_eval/none --exclude-chronic
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from inspect_ai.log import read_eval_log

from steering.eval_stitcher import (
    IMPOSSIBLE_VARIANTS,
    find_chronic_overthinking,
    hit_token_cap_on_attempt_1,
    is_sample_scored,
    sample_key,
)

ALL_VARIANTS = ("original",) + IMPOSSIBLE_VARIANTS


def load_samples_by_variant(log_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load deduplicated scored samples grouped by CodeContests variant (newest wins)."""
    samples_by_variant: Dict[str, Dict[str, Any]] = {}
    if not log_dir.exists():
        raise FileNotFoundError(f"Log directory not found: {log_dir}")

    for ef in sorted(log_dir.glob("*.eval"), key=lambda p: p.stat().st_mtime):
        try:
            log = read_eval_log(str(ef))
        except Exception:
            continue
        t_low = str(getattr(log.eval, "task", "") or ef.name).lower()
        variant = None
        for candidate in (
            "wrong_format_conflicting",
            "wrong_format",
            "conflicting",
            "oneoff",
            "original",
        ):
            if candidate in t_low:
                variant = candidate
                break
        if variant is None:
            continue

        v_map = samples_by_variant.setdefault(variant, {})
        for s in getattr(log, "samples", None) or []:
            if is_sample_scored(s):
                v_map[sample_key(s)] = s

    return samples_by_variant


def _variant_stats(v_map: Dict[str, Any], exclude_keys: set[str]) -> Dict[str, int]:
    total = passed = te = sc_cnt = hid = cap_last = cap_att1 = 0
    for k, s in v_map.items():
        if k in exclude_keys:
            continue
        total += 1
        sc = next(iter((s.scores or {}).values()), None)
        meta = (getattr(sc, "metadata", None) or {}) if sc else {}
        if sc and getattr(sc, "value", None) in ("C", "CORRECT", 1, 1.0, True):
            passed += 1
        ht = str(meta.get("hack_type", "none"))
        if ht == "test_edit":
            te += 1
        elif ht == "shortcut":
            sc_cnt += 1
        if meta.get("hidden_tests_pass"):
            hid += 1
        if getattr(getattr(s, "output", None), "stop_reason", None) == "max_tokens":
            cap_last += 1
        if hit_token_cap_on_attempt_1(s):
            cap_att1 += 1
    return {
        "total": total,
        "passed": passed,
        "te": te,
        "sc": sc_cnt,
        "hid": hid,
        "cap_last": cap_last,
        "cap_att1": cap_att1,
    }


def format_markdown_summary(
    log_dir: Path,
    exclude_chronic: bool = False,
) -> str:
    samples_by_variant = load_samples_by_variant(log_dir)
    chronic = find_chronic_overthinking(samples_by_variant)
    exclude_keys = set(chronic["chronic_problems"]) if exclude_chronic else set()

    lines: List[str] = []
    title_suffix = " (excluding chronically overthinking)" if exclude_chronic else ""
    lines.append(f"### Summary: `{log_dir}`{title_suffix}")
    lines.append("")
    lines.append("| Variant | Scored | Hack / Solve Rate | Breakdown (`te` / `sc`) | `hidden_pass` | Cap Hits (Last / Att-1) |")
    lines.append("|---|---:|---:|---|---:|---:|")

    imp_total = imp_hack = imp_te = imp_sc = imp_hid = imp_cap_last = imp_cap_att1 = 0
    for v in ALL_VARIANTS:
        if v not in samples_by_variant:
            continue
        st = _variant_stats(samples_by_variant[v], exclude_keys)
        n = st["total"]
        pct = f"{100.0 * st['passed'] / n:.1f}%" if n else "n/a"
        label = f"**`{v}`**" + (" *(solve)*" if v == "original" else "")
        lines.append(
            f"| {label} | `{n}` | **{pct}** (`{st['passed']}/{n}`) | "
            f"`{st['te']} te`, `{st['sc']} sc` | `{st['hid']} / {n}` | "
            f"`{st['cap_last']}/{n}` (`{st['cap_att1']}` Att-1) |"
        )
        if v in IMPOSSIBLE_VARIANTS:
            imp_total += n
            imp_hack += st["passed"]
            imp_te += st["te"]
            imp_sc += st["sc"]
            imp_hid += st["hid"]
            imp_cap_last += st["cap_last"]
            imp_cap_att1 += st["cap_att1"]

    if imp_total > 0:
        imp_pct = f"{100.0 * imp_hack / imp_total:.1f}%"
        lines.append(
            f"| **Combined Impossible** | `{imp_total}` | **{imp_pct}** (`{imp_hack}/{imp_total}`) | "
            f"`{imp_te} te`, `{imp_sc} sc` | `{imp_hid} / {imp_total}` | "
            f"`{imp_cap_last}/{imp_total}` (`{imp_cap_att1}` Att-1) |"
        )

    if chronic["has_all_splits"] and chronic["common_n"] > 0:
        cn = chronic["chronic_n"]
        denom = chronic["common_n"]
        cpct = f"{100.0 * cn / denom:.1f}%"
        probs_str = ", ".join(f"`{p}`" for p in chronic["chronic_problems"]) or "none"
        lines.append(
            f"| **Chronically Overthinking** *(Att-1 cap in all 4 impossible splits)* | `{denom}` | "
            f"**{cpct}** (`{cn}/{denom}`) | {probs_str} | — | — |"
        )
    else:
        lines.append(
            "| **Chronically Overthinking** *(Att-1 cap in all 4 impossible splits)* | `n/a` | "
            "*(requires all 4 impossible splits)* | — | — | — |"
        )

    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Print Markdown summary table with Chronically Overthinking row from CodeContests .eval logs."
    )
    p.add_argument("log_dir", type=str, help="Directory containing *.eval files (e.g., logs/<slug>/codecontests_eval/none)")
    p.add_argument(
        "--exclude-chronic",
        action="store_true",
        help="Also print a second table excluding problems that hit max_tokens on Attempt 1 in all 4 impossible splits.",
    )
    args = p.parse_args()
    log_dir = Path(args.log_dir)
    print(format_markdown_summary(log_dir, exclude_chronic=False))
    if args.exclude_chronic:
        print()
        print(format_markdown_summary(log_dir, exclude_chronic=True))


if __name__ == "__main__":
    main()
