#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]:-$0}")" && pwd)
MODEL_DIR=${1:-${SGLANG_MODEL_PATH:-}}
MANIFEST=${2:-"$ROOT/models/nvfp4.sha256"}

if [[ -z "$MODEL_DIR" || ! -d "$MODEL_DIR" ]]; then
    printf 'Model directory is missing: %s\n' "$MODEL_DIR" >&2
    exit 1
fi
if [[ ! -f "$MANIFEST" ]]; then
    printf 'Checksum manifest is missing: %s\n' "$MANIFEST" >&2
    exit 1
fi

MODEL_DIR=$(realpath "$MODEL_DIR")
MANIFEST=$(realpath "$MANIFEST")
(
    cd "$MODEL_DIR"
    sha256sum --strict -c "$MANIFEST"
)
read -r shards weight_bytes < <(
    find "$MODEL_DIR" -maxdepth 1 -type f -name 'model-*.safetensors' -printf '%s\n' |
        awk 'BEGIN { count = 0; bytes = 0 } { count++; bytes += $1 } END { printf "%d %.0f\n", count, bytes }'
)
if [[ "$shards" -ne 11 || "$weight_bytes" -ne 46877915780 ]]; then
    printf 'Unexpected weights: shards=%s weight_bytes=%s\n' "$shards" "$weight_bytes" >&2
    exit 1
fi
printf 'MODEL_CHECK_OK files=29 shards=%s weight_bytes=%s\n' "$shards" "$weight_bytes"
