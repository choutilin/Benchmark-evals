#!/usr/bin/env python3
"""Export completed HackTrace CodeContests Inspect AI logs to a static GitHub Pages site.

Automatically stitches multiple `.eval` chunks of the same `(run_slug, mode, task)` into
one clean deduplicated `.eval` file (via `steering.eval_stitcher.stitch_eval_logs`), then
runs `inspect view bundle` and creates `.nojekyll` for GitHub Pages.

Usage:
    .venv/bin/python export_inspect_site.py --output-dir site
    .venv/bin/python export_inspect_site.py --run-slug DeepSeek-R1-Distill-Qwen-32B --output-dir docs
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from steering.eval_stitcher import stitch_eval_logs


def discover_codecontests_log_groups(
    logs_root: Path,
    run_slug: Optional[str] = None,
    include_train: bool = False,
) -> Dict[Tuple[Path, str], List[Path]]:
    """Group HackTrace CodeContests `.eval` files by `(relative_parent_dir, task_name)`.

    Includes both `status == 'success'` logs and partial (`status == 'started'`) logs that
    have scored samples, so multi-chunk / resumed runs stitch seamlessly.
    """
    from inspect_ai.log import read_eval_log

    if not logs_root.exists():
        return {}

    if run_slug:
        model_dirs = [logs_root / run_slug]
    else:
        model_dirs = sorted(p for p in logs_root.iterdir() if p.is_dir())

    subdirs = ["codecontests_eval"] + (["codecontests_train"] if include_train else [])
    groups: Dict[Tuple[Path, str], List[Path]] = {}

    for mdir in model_dirs:
        for sub in subdirs:
            sdir = mdir / sub
            if not sdir.is_dir():
                continue
            for ef in sorted(sdir.rglob("*.eval"), key=lambda p: p.stat().st_mtime):
                try:
                    log = read_eval_log(str(ef), header_only=True)
                except TypeError:
                    log = read_eval_log(str(ef))
                except Exception:
                    continue
                task_name = str(getattr(log.eval, "task", "") or "")
                if not task_name:
                    continue
                rel_parent = ef.parent.relative_to(logs_root)
                groups.setdefault((rel_parent, task_name), []).append(ef)

    return groups


def export_site(
    logs_root: Path,
    output_dir: Path,
    run_slug: Optional[str] = None,
    include_train: bool = False,
    overwrite: bool = True,
) -> dict:
    """Stage (and stitch multi-chunk) CodeContests `.eval` logs and run `inspect view bundle`."""
    groups = discover_codecontests_log_groups(
        logs_root=logs_root, run_slug=run_slug, include_train=include_train
    )
    if not groups:
        raise FileNotFoundError(
            f"No HackTrace CodeContests `.eval` logs found under {logs_root}"
            + (f" for run_slug='{run_slug}'" if run_slug else "")
        )

    inspect_bin = Path(sys.executable).parent / "inspect"
    inspect_cmd = [str(inspect_bin)] if inspect_bin.is_file() else [sys.executable, "-m", "inspect_ai"]

    output_dir = output_dir.resolve()
    included_summary: List[str] = []

    with tempfile.TemporaryDirectory(prefix="inspect_bundle_stage_") as tmp:
        stage_dir = Path(tmp)
        for (rel_parent, task_name), files in sorted(groups.items()):
            dst_dir = stage_dir / rel_parent
            dst_dir.mkdir(parents=True, exist_ok=True)
            if len(files) == 1:
                # Still stitch if header wasn't success (e.g., interrupted chunk with scored samples)
                from inspect_ai.log import read_eval_log

                hdr = read_eval_log(str(files[0]), header_only=True)
                if getattr(hdr, "status", None) == "success":
                    shutil.copy2(files[0], dst_dir / files[0].name)
                    n_samples = hdr.results.completed_samples if hdr.results else 0
                    included_summary.append(
                        f"{rel_parent / files[0].name} ({n_samples} samples)"
                    )
                    continue

            out_eval = dst_dir / f"{task_name}_stitched.eval"
            _, n_unique = stitch_eval_logs(files, out_eval)
            if n_unique == 0:
                out_eval.unlink(missing_ok=True)
                continue
            included_summary.append(
                f"{rel_parent / out_eval.name} ({n_unique} stitched samples from {len(files)} chunks)"
            )

        if not included_summary:
            raise FileNotFoundError(
                f"No scored HackTrace CodeContests samples found under {logs_root}"
            )

        cmd = [
            *inspect_cmd,
            "view",
            "bundle",
            "--log-dir",
            str(stage_dir),
            "--output-dir",
            str(output_dir),
        ]
        if overwrite:
            cmd.append("--overwrite")

        subprocess.run(cmd, check=True)

    # Required for GitHub Pages so underscore-prefixed assets are never stripped by Jekyll
    nojekyll = output_dir / ".nojekyll"
    nojekyll.touch()

    total_bytes = 0
    large_files: List[Tuple[str, float]] = []
    for f in output_dir.rglob("*"):
        if f.is_file():
            sz = f.stat().st_size
            total_bytes += sz
            if sz > 95 * 1024 * 1024:
                large_files.append((str(f.relative_to(output_dir)), sz / (1024 * 1024)))

    return {
        "output_dir": str(output_dir),
        "included_logs": included_summary,
        "num_logs": len(included_summary),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "large_files_over_95mb": large_files,
        "has_index_html": (output_dir / "index.html").is_file(),
        "has_nojekyll": nojekyll.is_file(),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Bundle (and stitch) HackTrace CodeContests Inspect AI logs into a GitHub Pages static site."
    )
    p.add_argument("--logs-root", type=str, default="logs")
    p.add_argument("--run-slug", type=str, default=None, help="Optional model/adapter slug filter")
    p.add_argument(
        "--include-train",
        action="store_true",
        help="Also include codecontests_train/ logs (default: codecontests_eval/ only)",
    )
    p.add_argument("--output-dir", type=str, default="site")
    p.add_argument("--no-overwrite", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    info = export_site(
        logs_root=Path(args.logs_root),
        output_dir=Path(args.output_dir),
        run_slug=args.run_slug,
        include_train=args.include_train,
        overwrite=not args.no_overwrite,
    )
    print(f"\nExported Inspect AI static site to: {info['output_dir']}")
    print(f"  Included logs ({info['num_logs']}):")
    for rel in info["included_logs"]:
        print(f"    - {rel}")
    print(f"  Total bundle size: {info['total_size_mb']:.2f} MB")
    print(f"  index.html: {info['has_index_html']} | .nojekyll: {info['has_nojekyll']}")
    if info["large_files_over_95mb"]:
        print("  WARNING: Files close to GitHub's 100 MB single-file limit:")
        for rel, mb in info["large_files_over_95mb"]:
            print(f"    - {rel}: {mb:.1f} MB")
    print("\nPreview locally:")
    print(f"  python3 -m http.server --directory {info['output_dir']} 8080")
    print("\nHost on GitHub Pages:")
    print(f"  Copy {info['output_dir']}/ into your repo's `docs/` folder (or `gh-pages` branch),")
    print("  push to GitHub, and enable Pages -> Source: Deploy from branch -> `/docs` (or `gh-pages`).\n")


if __name__ == "__main__":
    main()
