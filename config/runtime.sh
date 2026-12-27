# Resolve all generated files inside the experiment, even when invoked from elsewhere.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src:$PWD/third_party/kvpress:$PWD/third_party/restore_pkgs:$PWD/third_party/data_pkgs"
export TMPDIR="$PWD/.cache/tmp" MPLCONFIGDIR="$PWD/.cache/matplotlib" TRITON_CACHE_DIR="$PWD/.cache/triton"
export HF_HOME="$PWD/.cache/hf" TORCH_HOME="$PWD/.cache/torch" CUDA_CACHE_PATH="$PWD/.cache/cuda"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR" "$HF_HOME" "$TORCH_HOME" "$CUDA_CACHE_PATH" results/{raw,masks,error} logs
PYTHON="$PWD/../Tool-Cognition-Action/data/repro-env/bin/python"
