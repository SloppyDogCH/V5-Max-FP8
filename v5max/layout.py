"""Local state belongs to this checkout. No host ComfyUI discovery."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".local"
UP = LOCAL / "upstream"
COMFY = UP / "ComfyUI"
NODE = UP / "ComfyUI-Drama3"
BIN = LOCAL / "bin"
CACHE = LOCAL / "cache"
MODELS = LOCAL / "models"
MODEL = MODELS / "model.safetensors"
CODEC = MODELS / "codec.safetensors"
OUTPUT = LOCAL / "outputs"
PROFILE = json.loads((ROOT / "v5max/profile.json").read_text("utf8"))

def isolated_env():
    env = {k:v for k,v in os.environ.items() if not k.upper().startswith(("PYTHON", "D3_", "V3_", "V4_", "V5_"))}
    env.update(PROFILE)
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HOME=str(LOCAL / "hf"), TORCH_HOME=str(LOCAL / "torch"),
               CUDA_CACHE_PATH=str(LOCAL / "cuda"), TORCHINDUCTOR_CACHE_DIR=str(LOCAL / "inductor"))
    return env
