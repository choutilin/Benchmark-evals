#!/usr/bin/env bash
# Safely back up Antigravity CLI conversations, artifacts, and settings to a compressed tarball.
#
# - Uses SQLite's online backup API for `conversation_summaries.db` (safe while `agy` is running).
# - Strictly EXCLUDES OAuth login tokens (`antigravity-oauth-token-unified*`) and runtime caches.
#
# Usage:
#   ~/Benchmark-evals/backup_agy.sh [output_path]
# Default output_path: ~/antigravity-backup.tar.gz

set -euo pipefail

AGY_DIR="${AGY_DIR:-$HOME/.gemini/antigravity-cli}"
OUT_PATH="${1:-$HOME/antigravity-backup.tar.gz}"

if [ ! -d "$AGY_DIR" ]; then
  echo "ERROR: Antigravity directory not found at $AGY_DIR" >&2
  exit 1
fi

STAGE_DIR="$(mktemp -d -t agy_backup_XXXXXX)"
trap 'rm -rf "$STAGE_DIR"' EXIT

echo "==> Staging Antigravity conversations, artifacts, and metadata from $AGY_DIR ..."

# Copy directories (conversations, brain, annotations, implicit, media_cas)
for d in conversations brain annotations implicit media_cas; do
  if [ -d "$AGY_DIR/$d" ]; then
    rsync -a "$AGY_DIR/$d" "$STAGE_DIR/"
  fi
done

# Copy non-secret metadata/settings files
for f in history.jsonl settings.json jetbox_summaries_proto.pb jetski_state.pbtxt; do
  if [ -f "$AGY_DIR/$f" ]; then
    cp -p "$AGY_DIR/$f" "$STAGE_DIR/"
  fi
done

# Consistent online SQLite backup of conversation_summaries.db (avoids WAL corruption)
if [ -f "$AGY_DIR/conversation_summaries.db" ]; then
  python3 - "$AGY_DIR/conversation_summaries.db" "$STAGE_DIR/conversation_summaries.db" <<'PY'
import sqlite3, sys
src_path, dst_path = sys.argv[1], sys.argv[2]
src = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
dst = sqlite3.connect(dst_path)
with dst:
    src.backup(dst)
dst.close()
src.close()
PY
fi

# Paranoid security check: ensure no OAuth token files were staged
if find "$STAGE_DIR" -iname '*oauth*' -o -iname '*token*' | grep -q .; then
  echo "ERROR: Unexpected token/oauth file found in staging dir; aborting!" >&2
  find "$STAGE_DIR" -iname '*oauth*' -o -iname '*token*' >&2
  exit 1
fi

echo "==> Creating archive $OUT_PATH ..."
tar -czf "$OUT_PATH" -C "$STAGE_DIR" .
chmod 600 "$OUT_PATH"

SIZE_HUMAN="$(du -h "$OUT_PATH" | awk '{print $1}')"
echo "==> Done! Created $OUT_PATH ($SIZE_HUMAN, mode 600)"
echo ""
echo "Verify zero OAuth files:"
echo "  tar -tzf $OUT_PATH | grep -i oauth || echo 'OK (none)'"
echo ""
echo "Restore on a fresh VM (after installing & signing into agy once, then exiting agy):"
echo "  tar -xzf ~/antigravity-backup.tar.gz -C ~/.gemini/antigravity-cli/"
