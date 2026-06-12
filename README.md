# 🧹 AI Image Noise Reduction App

A powerful, fully local AI-powered image denoising application built with **Python + Gradio + PyTorch**.

Supports **multiple deep learning models**, **real camera noise reduction**, **denoising strength control**, and easy model management.

Designed to run 100% locally on your machine (especially optimized for RTX 4090 and high-end NVIDIA GPUs).

---

## ✨ Features (v3.0)

### Core Capabilities
- **Real Camera Noise Reduction** (especially strong with RIDNet)
- **Multiple AI Models** support (Traditional + Deep Learning)
- **Denoising Strength Slider** — Control how aggressive the denoising is
- **Batch Processing** with ZIP download
- **Synthetic Noise Testing** with PSNR & SSIM metrics
- **Model Management System** — Download, switch, and manage models easily

### Model Support
- Traditional method (`fastNlMeansDenoisingColored`)
- DnCNN variants (Color Blind, Sigma 25)
- FFDNet
- RIDNet (excellent for real smartphone/low-light photos)
- Easy to add more models (via KAIR or manual `.pth` files)

### Technical Features
- Automatic CUDA detection (uses your RTX 4090)
- Clean modern UI with dark-friendly theme
- 100% offline after model download
- Easy to extend and customize

---

## 🚀 Quick Start

### 1. Installation

```bash
cd image-denoise-app

python -m venv venv
venv\Scripts\Activate.bat          # Windows
# OR
source venv/bin/activate           # Linux/macOS

pip install -r requirements.txt