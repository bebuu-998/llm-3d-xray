# LLM 3D Visualizer (`Qwen3-0.6B`)

A local 3D transformer visualizer for `Qwen3-0.6B` that shows all 28 layers, real neuron activations, word-to-word attention beams, top-5 next-token probabilities, and live math calculations on every generated token.

Runs locally on a regular laptop (Windows AMD/Intel integrated GPU via DirectML, NVIDIA CUDA, Apple Silicon MPS, or CPU) with zero cloud APIs.

---

## How It Works

Every time `Qwen/Qwen3-0.6B` (`28 layers`, `d_model = 1024`, `16 attention heads`, `head_dim = 128`) generates a token, `xray_engine.py` captures real internal tensors directly from PyTorch:

1. **3D 28-Layer Tower (`L00`–`L27`):** Pre- and post-forward hooks on every decoder layer compute the real residual delta (`Δh = h_out - h_in`). Each layer's 1024-dim delta is folded into 16 mean-signed neuron bands (`448` live bands across all 28 layers). Zooming in (`>= 1.5x`) or clicking any layer displays the real signed values (`+` cyan / `-` amber) inside the 3D plane.
2. **Live Attention Beams (`softmax(Q·Kᵀ / √128)`):** Single-token KV-cache decoding runs with eager attention (`output_attentions=True`), pulling real head-averaged attention weights over all previous tokens to draw word-to-word arcs with exact `%` labels and Shannon entropy (`H` in bits).
3. **Live Word Picker:** Shows the top-5 candidate tokens, raw logits (`z`), softmax probabilities (`T = 0.55`, top-p `0.9`), and highlights the exact token picked at each step.
4. **Live Transformer Math:** Streams real per-step values for `RMSNorm`, attention `max_w` and entropy, per-layer residual norms (`‖Δh‖`), and sampling vocabulary entropy (`H_vocab`).
5. **DirectML FP32 note:** `Qwen3-0.6B` is trained in `bfloat16`. Running it in `float16` on Windows DirectML overflows past `65,504` into `NaN` logits, so DirectML defaults to `float32` (with automatic CPU FP32 fallback if GPU init fails).

---

## Setup Guide

### Prerequisites
- Python **3.11 or 3.12** (Python 3.12 recommended for `torch-directml` on Windows)
- ~2 GB free disk space (`Qwen/Qwen3-0.6B` downloads automatically on first launch)
- 8 GB+ RAM (16 GB recommended)

### Option 1: Windows with AMD / Intel Integrated GPU (DirectML)

```powershell
git clone https://github.com/bebuu-998/llm-3d-xray.git
cd llm-3d-xray

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-windows-amd.txt
```

### Option 2: CPU Only / NVIDIA CUDA / macOS Apple Silicon

```bash
git clone https://github.com/bebuu-998/llm-3d-xray.git
cd llm-3d-xray

python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the App

### Windows
Double-click `launch.bat`, or run:

```powershell
.\launch.bat
```

### Any OS
```bash
python server.py --device gpu
```

To force CPU mode:
```bash
python server.py --device cpu
```

On first run, `Qwen/Qwen3-0.6B` (~1.5 GB) is downloaded into `models/Qwen3-0.6B`. After that, it runs completely offline at `http://127.0.0.1:8790` and opens a local app window automatically.

---

## Controls

- **Drag on 3D canvas:** Smooth orbit rotation
- **Scroll wheel / `-` `+` buttons:** Zoom (`0.6x` – `3.6x`; zoom `>= 1.5x` reveals real signed neuron numbers inside layers)
- **Click any 3D layer:** Lock inspection onto that layer's exact attention arcs, neuron numbers, and math telemetry
- **`ORBIT: ON/OFF` / `RESET`:** Toggle auto-orbit or reset camera and layer selection

---

## Project Structure

- `xray_engine.py` — PyTorch loader for `Qwen3-0.6B`, 28-layer hooks, neuron bands, attention extraction, and live math telemetry
- `server.py` — Local FastAPI + WebSocket server (`127.0.0.1:8790`) and local app window launcher
- `static/index.html` — Zero-dependency HTML5 Canvas 3D visualizer, attention beam diagram, token picker, and math panel
- `launch.bat` — Windows launcher
- `requirements.txt` / `requirements-windows-amd.txt` — Python dependencies
