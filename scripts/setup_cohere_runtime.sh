#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_DIR="${1:-${PROJECT_ROOT}/.venv_cohere}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "runtime: env=${ENV_DIR}"

"${PYTHON_BIN}" -m venv "${ENV_DIR}"
"${ENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${ENV_DIR}/bin/python" -m pip install \
  "mlx>=0.25.2" \
  "mlx-lm>=0.28.0" \
  "numpy>=1.26.4" \
  "huggingface_hub>=1.0" \
  "transformers>=5.0.0" \
  "tqdm>=4.67.1" \
  "sounddevice==0.5.3" \
  "miniaudio>=1.61" \
  "pyloudnorm>=0.2.0" \
  "librosa==0.11.0" \
  "soundfile" \
  "protobuf>=6.33.5" \
  "sentencepiece>=0.2.0"
"${ENV_DIR}/bin/python" -m pip install --no-deps -e "${PROJECT_ROOT}/vendor/mlx-audio"

echo "runtime: done"
echo "runtime: python=${ENV_DIR}/bin/python"
