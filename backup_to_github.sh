#!/usr/bin/env bash
# Reusable 1-command backup of ~/ImpossibleBench, ~/HackTrace, logs, checkpoints,
# requirements-lock.txt, and GitHub Pages Inspect AI viewer (docs/) to GitHub.
#
# Strictly read-only on ~/ImpossibleBench and ~/HackTrace (safe to run while live
# evaluations are running in another session!).
#
# Usage:
#   ~/Benchmark-evals/backup_to_github.sh "Commit message here"

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IB_SRC="${IB_SRC:-$HOME/ImpossibleBench}"
HT_SRC="${HT_SRC:-$HOME/HackTrace}"
COMMIT_MSG="${1:-Backup code, eval logs, checkpoints, and Inspect docs ($(date -u '+%Y-%m-%d %H:%M UTC'))}"

echo "==> Syncing $IB_SRC -> $REPO_DIR/ImpossibleBench/ (read-only)"
rsync -a --delete \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' \
  --exclude='site/' \
  --exclude='*.safetensors' \
  --exclude='*.bin' \
  --exclude='.env*' \
  "$IB_SRC/" "$REPO_DIR/ImpossibleBench/"

echo "==> Syncing $HT_SRC -> $REPO_DIR/HackTrace/ (read-only)"
rsync -a --delete \
  --exclude='.git/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' \
  --exclude='.env*' \
  "$HT_SRC/" "$REPO_DIR/HackTrace/"

if [ -x "$IB_SRC/.venv/bin/python" ] && command -v uv >/dev/null 2>&1; then
  echo "==> Freezing Python environment -> $REPO_DIR/requirements-lock.txt"
  uv pip freeze --python "$IB_SRC/.venv/bin/python" > "$REPO_DIR/requirements-lock.txt"
fi

if [ -f "$IB_SRC/export_inspect_site.py" ] && [ -x "$IB_SRC/.venv/bin/python" ]; then
  echo "==> Exporting stitched Inspect AI static site -> $REPO_DIR/docs/"
  (cd "$IB_SRC" && .venv/bin/python export_inspect_site.py \
    --logs-root "$IB_SRC/logs" \
    --output-dir "$REPO_DIR/docs")
fi

cd "$REPO_DIR"

# Ensure git author email is configured locally if not set globally
if ! git config user.email >/dev/null 2>&1; then
  GH_USER="$(git config user.name 2>/dev/null || echo 'choutilin')"
  git config user.email "${GH_USER}@users.noreply.github.com"
fi

# Safety check: refuse to push any single file > 95 MB
LARGE_FILES="$(find "$REPO_DIR" -path "$REPO_DIR/.git" -prune -o -type f -size +95M -print)"
if [ -n "$LARGE_FILES" ]; then
  echo "ERROR: Refusing to push files larger than 95 MB:" >&2
  echo "$LARGE_FILES" >&2
  exit 1
fi

git add -A

if git diff --cached --quiet; then
  echo "==> Nothing changed since last backup."
  exit 0
fi

echo "==> Committing & pushing to origin main..."
git commit -m "$COMMIT_MSG"
git push -u origin main
echo "==> Backup complete!"
