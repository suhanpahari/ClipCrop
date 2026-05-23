#!/usr/bin/env bash
# Wrapper that runs pipeline.py with the correct Python environment.
# Usage:
#   ./run.sh index --video /path/to/video.mp4 --output ./index/
#   ./run.sh query --index ./index/ --image /path/to/query.jpg
#   ./run.sh query --index ./index/ --clip /path/to/query.mp4
#   ./run.sh query --index ./index/ --text "person entering a red building"

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# GPU 2 has MIG mode enabled which breaks PyTorch device enumeration.
# Pin to GPU 1 (A100-80GB, non-MIG).
PYTHONNOUSERSITE=1 \
CUDA_VISIBLE_DEVICES=1 \
  conda run -n vdo \
  python3.10 "$SCRIPT_DIR/pipeline.py" "$@"
