#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${1:-${ROOT_DIR}/configs/qwen_image_edit_plus_minimal.yaml}"

if [[ $# -gt 0 ]]; then
  shift
fi

GPU_IDS="${GPU_IDS:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-}"
MAIN_PROCESS_PORT="${MAIN_PROCESS_PORT:-29500}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"
PYTHON_BIN="${PYTHON_BIN:-python}"
QWEN_ATTN_IMPLEMENTATION="${QWEN_ATTN_IMPLEMENTATION:-sdpa}"

find_cuda_stub_dir() {
  local candidate
  for candidate in \
    "${CUDA_STUB_DIR:-}" \
    /usr/local/cuda/targets/x86_64-linux/lib/stubs \
    /usr/local/cuda-*/targets/x86_64-linux/lib/stubs
  do
    if [[ -n "${candidate}" && -f "${candidate}/libcuda.so" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

if [[ -z "${NUM_PROCESSES}" ]]; then
  IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
  NUM_PROCESSES="${#GPU_ARRAY[@]}"
fi

export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
export QWEN_ATTN_IMPLEMENTATION

# Triton links a small helper against libcuda.so on first use. Many driver
# installs only provide libcuda.so.1, so prefer CUDA stub libraries if present.
if [[ "${QWEN_ATTN_IMPLEMENTATION}" == "flash_attention_2" ]]; then
  if CUDA_STUB_DIR_FOUND="$(find_cuda_stub_dir)"; then
    export LIBRARY_PATH="${CUDA_STUB_DIR_FOUND}:${LIBRARY_PATH:-}"
  fi
fi

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

required = [
    ("torch", "PyTorch"),
    ("torchvision", "Torchvision"),
    ("accelerate", "Accelerate"),
]

missing = []
for module_name, display_name in required:
    try:
        importlib.import_module(module_name)
    except Exception as exc:
        missing.append((display_name, module_name, repr(exc)))

if missing:
    lines = [
        "Missing runtime dependencies before training launch:",
    ]
    for display_name, module_name, err in missing:
        lines.append(f"- {display_name} ({module_name}): {err}")
    lines.extend(
        [
            "",
            "Install torch and torchvision that match your CUDA version first, then reinstall project dependencies.",
            "Example:",
            "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128",
            "  pip install -r requirements.txt",
            "  pip install -e .",
        ]
    )
    raise SystemExit("\n".join(lines))
PY

exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --num_processes "${NUM_PROCESSES}" \
  --gpu_ids "${GPU_IDS}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  --mixed_precision "${MIXED_PRECISION}" \
  -m qflux.main \
  --config "${CONFIG_PATH}" \
  "$@"
