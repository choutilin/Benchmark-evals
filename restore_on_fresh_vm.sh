#!/usr/bin/env bash
# 1-command restore script for a fresh GPU VM.
#
# Usage (after cloning):
#   git clone https://github.com/choutilin/Benchmark-evals.git ~/Benchmark-evals
#   ~/Benchmark-evals/restore_on_fresh_vm.sh
#
# Optional flags:
#   --force                             Overwrite existing ~/ImpossibleBench or ~/HackTrace
#   --download-model <hf_repo_id>       Download HF model to ~/<repo_basename>/
#   --torch-index <url>                 PyTorch wheel index (default: CUDA 12.8 for Blackwell)

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORCE=0
DOWNLOAD_MODEL=""
TORCH_INDEX="https://download.pytorch.org/whl/cu128"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    --download-model) DOWNLOAD_MODEL="$2"; shift 2 ;;
    --torch-index) TORCH_INDEX="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

restore_dir() {
  local src="$1"
  local dst="$2"
  if [ -e "$dst" ] && [ "$FORCE" -ne 1 ]; then
    echo "ERROR: $dst already exists. Pass --force to overwrite." >&2
    exit 1
  fi
  echo "==> Restoring $src -> $dst"
  mkdir -p "$dst"
  rsync -a "$src/" "$dst/"
}

restore_dir "$REPO_DIR/ImpossibleBench" "$HOME/ImpossibleBench"
restore_dir "$REPO_DIR/HackTrace" "$HOME/HackTrace"

echo "==> Ensuring python3.12-dev (needed by Triton) is installed..."
if [ ! -f /usr/include/python3.12/Python.h ]; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq python3.12-dev
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Configuring Docker sandbox access & pulling Inspect AI image..."
if command -v docker >/dev/null 2>&1; then
  if ! id -nG "$USER" | grep -qw docker; then
    sudo usermod -aG docker "$USER"
  fi
  sg docker -c "docker pull aisiuk/inspect-tool-support:latest" || echo "Warning: docker pull skipped"
else
  echo "Warning: docker not installed; install Docker for sandbox='docker' evaluations."
fi

echo "==> Creating ~/ImpossibleBench/.venv and installing packages..."
cd "$HOME/ImpossibleBench"
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch --index-url "$TORCH_INDEX"
uv pip install --python .venv/bin/python \
  -e "$HOME/ImpossibleBench" \
  transformers accelerate peft fastapi uvicorn openai scikit-learn \
  pytest httpx safetensors sentencepiece protobuf huggingface-hub
uv pip install --python .venv/bin/python --no-deps -e "$HOME/HackTrace"

if [ -n "$DOWNLOAD_MODEL" ]; then
  MODEL_DIR="$HOME/$(basename "$DOWNLOAD_MODEL")"
  echo "==> Downloading $DOWNLOAD_MODEL -> $MODEL_DIR ..."
  .venv/bin/hf download "$DOWNLOAD_MODEL" --local-dir "$MODEL_DIR"
fi

echo "==> Running unit tests to verify fresh VM setup..."
.venv/bin/python -m pytest -v tests/

echo ""
echo "==> Restore complete! Your ~/ImpossibleBench (with logs & checkpoints) and ~/HackTrace are ready."
echo "    Remember to set ~/.cache/huggingface/token if downloading gated/rate-limited HF models."
