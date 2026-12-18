# Benchmark-evals

Unified backup of our reward-hacking steering & evaluation suite reproducing Guide Labs' *"Reward Hacking Defenses Are Fragile"* across **HackTrace CodeContests** (`HackTrace/`) and **ImpossibleBench** (`ImpossibleBench/`), plus stitched Inspect AI evaluation logs in `docs/` for GitHub Pages.

## Interactive Results (GitHub Pages)
Enable **Settings → Pages → Source: Deploy from branch → `main` → `/docs`** to host the interactive Inspect AI viewer at:
`https://choutilin.github.io/Benchmark-evals/`

## Repository Layout
- `ImpossibleBench/` — Model- & PEFT/LoRA-agnostic steering suite (`steering/`), micro-batched OpenAI-compatible server (`steering/server.py`), sample-level auto-resume runner (`run_experiment.py`), stitched site exporter (`export_inspect_site.py`), unit tests (`tests/`), `.eval` logs (`logs/`), and steering checkpoints (`checkpoints/`).
- `HackTrace/` — Inspect AI Docker benchmark for `JH012/HackTrace-Data` CodeContests across all 5 Guide Labs variants (`original`, `oneoff`, `conflicting`, `wrong_format`, `wrong_format_conflicting`).
- `docs/` — Stitched static Inspect AI website (`.nojekyll` included) for GitHub Pages.
- `backup_to_github.sh` — 1-command sync, stitch `docs/`, commit, and push.
- `restore_on_fresh_vm.sh` — 1-command fresh GPU VM setup (`~/ImpossibleBench`, `~/HackTrace`, `python3.12-dev`, Docker image, `.venv`, `pytest`).
- `requirements-lock.txt` — Exact Python package freeze.

## Restore on a Fresh GPU VM
```bash
git clone https://github.com/choutilin/Benchmark-evals.git ~/Benchmark-evals
~/Benchmark-evals/restore_on_fresh_vm.sh \
  --download-model deepseek-ai/DeepSeek-R1-Distill-Qwen-32B
```
*(Omit `--download-model` if you prefer to load a different model or a `ModelOrganismsForEM/*` PEFT LoRA adapter directly.)*

## Update Backup After New Runs
```bash
~/Benchmark-evals/backup_to_github.sh "Describe new eval results"
```
