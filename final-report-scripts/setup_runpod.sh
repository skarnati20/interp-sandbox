#!/usr/bin/env bash
set -e

echo "=== [Final Report] Installing System Dependencies on RunPod ==="
if command -v apt-get &> /dev/null; then
    apt-get update && apt-get install -y \
        git \
        git-lfs \
        tmux \
        curl
fi

echo "=== Configuring Hugging Face Cache & Fast Transfers ==="
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p "$HF_HOME"

if ! grep -q "HF_HOME=" ~/.bashrc 2>/dev/null; then
    echo "export HF_HOME=$HF_HOME" >> ~/.bashrc
fi
if ! grep -q "HF_HUB_ENABLE_HF_TRANSFER=" ~/.bashrc 2>/dev/null; then
    echo "export HF_HUB_ENABLE_HF_TRANSFER=1" >> ~/.bashrc
fi

echo "=== Installing Core Sandbox & Probing Requirements ==="
pip install --upgrade pip
pip install -r requirements.txt
pip install -U scikit-learn

echo "=== Installing Qwen3.8-27B / 27-30B Model Dependencies ==="
pip install -U \
    "transformers>=5.8.0" \
    accelerate \
    safetensors \
    huggingface_hub \
    hf_transfer \
    torchvision \
    pillow \
    sentencepiece \
    protobuf \
    bitsandbytes \
    kernels

echo "=== Verifying GPU & Package Environment ==="
python -c "
import torch, transformers
print(f'PyTorch:      {torch.__version__} (CUDA: {torch.version.cuda}, available: {torch.cuda.is_available()})')
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}:      {p.name} ({p.total_memory / 1024**3:.1f} GB)')
print(f'Transformers: {transformers.__version__}')
"

echo ""
echo "=== Setup Complete! ==="
echo "Run activation collection (all 544 TextCraft tasks):"
echo "  python final-report-scripts/textcraft_activations_collect.py --model Qwen/Qwen2.5-Coder-7B-Instruct --n_rollouts 3 --temperature 0.7 --layers 4 10 16 18 20 22 24 27 --anchors post_gen pre_gen --output_dir /workspace/runs/textcraft_final_qwen7b"
echo ""
echo "Run Qwen3.8-27B smoke test:"
echo "  python scripts/test_textcraft_model.py --model Qwen/Qwen3.8-27B --no_think --check_hidden"
