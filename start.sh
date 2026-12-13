#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_ENABLE_HF_TRANSFER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Activate Vast.ai PyTorch venv if present (vastai/pytorch images put torch in /venv/main)
if [ -f /venv/main/bin/activate ]; then
  # shellcheck disable=SC1091
  source /venv/main/bin/activate
fi
echo "Using Python: $(which python) ($(python --version 2>&1))"

mkdir -p /workspace/logs
exec 9>/workspace/logs/start.lock
if ! flock -n 9; then
  echo "Another start.sh instance is already running; exiting duplicate."
  exit 0
fi

# Mirror setup & weight download milestones into model_server.log so Vast PyWorker sees live on_info progress!
log_step() {
  echo "$1"
  echo "$1" >> /workspace/logs/model_server.log
}

log_step "=== [1/5] Installing system packages ==="
apt-get update -qq
apt-get install -y -qq ffmpeg libsndfile1 git git-lfs curl ninja-build > /dev/null

log_step "=== [2/5] Downloading InfiniteTalk repo ==="
if [ ! -d /workspace/InfiniteTalk/.git ]; then
  rm -rf /workspace/InfiniteTalk
  git clone --depth 1 https://github.com/MeiGen-AI/InfiniteTalk.git /workspace/InfiniteTalk
fi
mkdir -p /workspace/InfiniteTalk/weights

log_step "=== [3/5] Installing Python dependencies + flash-attn + SageAttention ==="
pip install -q --no-cache-dir \
  "numpy<2.0" \
  "huggingface_hub>=0.26.0,<1.0.0" hf_transfer \
  "transformers==4.49.0" "diffusers==0.32.2" "accelerate==1.3.0" \
  "tokenizers>=0.20.3" "safetensors==0.5.3" \
  opencv-python-headless imageio "imageio[ffmpeg]" imageio-ffmpeg \
  easydict ftfy dashscope scikit-image loguru tqdm \
  pyloudnorm optimum-quanto==0.2.6 scenedetect moviepy==1.0.3 decord \
  librosa soundfile einops omegaconf SentencePiece peft \
  xfuser==0.4.1 "misaki[en]" packaging wheel requests \
  fastapi "uvicorn[standard]" vastai-sdk

pip install -q --no-cache-dir --no-deps xformers==0.0.28.post1 || \
  pip install -q --no-cache-dir --no-deps xformers==0.0.28.post1 --index-url https://download.pytorch.org/whl/cu124

PYVER=$(python -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')")
pip install -q --no-cache-dir --no-build-isolation \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-${PYVER}-${PYVER}-linux_x86_64.whl" \
  || pip install -q --no-cache-dir --no-build-isolation "flash_attn==2.7.4.post1"

# Install SageAttention (fast wheel or build, non-fatal fallback to FlashAttention-2)
pip install -q --no-cache-dir "sageattention==1.0.6" || true

log_step "=== [4/5] Downloading InfiniteTalk 14B (BF16) + LightX2V weights ==="
python - <<'PY' | tee -a /workspace/logs/model_server.log
from huggingface_hub import snapshot_download, hf_hub_download
import os

base = "/workspace/InfiniteTalk/weights"

# Default USE_FP8=0: full native BF16 weights for crisp 10/10 4-step LightX2V quality on 48GB GPUs
use_fp8 = os.environ.get("USE_FP8", "0") == "1"
ignore_pats = ["diffusion_pytorch_model*.safetensors", "diffusion_pytorch_model.safetensors.index.json"] if use_fp8 else None
print(f"Downloading Wan2.1-I2V-14B-480P (use_fp8={use_fp8})...", flush=True)
snapshot_download(
    repo_id="Wan-AI/Wan2.1-I2V-14B-480P",
    local_dir=os.path.join(base, "Wan2.1-I2V-14B-480P"),
    ignore_patterns=ignore_pats,
)

print("Downloading chinese-wav2vec2-base...", flush=True)
snapshot_download(
    repo_id="TencentGameMate/chinese-wav2vec2-base",
    local_dir=os.path.join(base, "chinese-wav2vec2-base"),
)
hf_hub_download(
    repo_id="TencentGameMate/chinese-wav2vec2-base",
    filename="model.safetensors",
    revision="refs/pr/1",
    local_dir=os.path.join(base, "chinese-wav2vec2-base"),
)

if use_fp8:
    it_patterns = ["single/*", "quant_models/infinitetalk_single_fp8*", "quant_models/t5_fp8*", "quant_models/t5_map_fp8*"]
else:
    it_patterns = ["single/*"]
print(f"Downloading MeiGen-AI/InfiniteTalk (patterns={it_patterns})...", flush=True)
snapshot_download(
    repo_id="MeiGen-AI/InfiniteTalk",
    allow_patterns=it_patterns,
    local_dir=os.path.join(base, "InfiniteTalk"),
)

print("Downloading LightX2V 4-step LoRA...", flush=True)
hf_hub_download(
    repo_id="Kijai/WanVideo_comfy",
    filename="Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors",
    local_dir=base,
)
print("WEIGHTS READY!", flush=True)
PY

log_step "=== [5/5] Starting persistent FastAPI model server ==="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
nohup uvicorn model_server:app --host 0.0.0.0 --port "${MODEL_SERVER_PORT:-8000}" >> /workspace/logs/model_server.log 2>&1 </dev/null &
echo "MODEL_SERVER_PID=$!"

if [ "${RUN_PYWORKER:-0}" = "1" ]; then
  echo "Starting Vast.ai PyWorker..."
  python worker.py
fi
