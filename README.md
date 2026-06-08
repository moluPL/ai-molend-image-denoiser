# AI Image Noise Reduction App

A fast, local-first desktop-style web app for reducing noise in images using deep learning (AI). Built with **Python + Gradio + PyTorch**.

- **Upload real photos** (phone cameras, low-light, etc.) and denoise them
- **Test with synthetic noise** (Gaussian, Poisson, Salt & Pepper, etc.) + see quantitative metrics (PSNR / SSIM)
- **Batch processing** support
- **Dark mode** friendly modern UI
- Runs **100% locally** on your machine (great on RTX 4090 / high-end GPUs)
- No data leaves your computer

Perfect for learning, portfolio, and as a foundation for a real product.

## Features (Current & Planned)

**v1 (this version)**
- Single + batch image denoising
- Real photo support + synthetic noise testing mode
- Before/after visual comparison
- Basic quantitative metrics when ground truth available
- CUDA acceleration (auto-detected)
- Dark / light friendly theme
- Download denoised results (single or ZIP for batch)

**Coming soon**
- Better real-camera-noise specialized model (trained on SIDD / real datasets)
- Custom model training tab (fine-tune on your own data)
- More noise types + advanced metrics (NIQE, LPIPS, etc.)
- Video frame denoising
- One-click installer / executable packaging

## Quick Start (Local Run)

### 1. Clone or Download
```bash
git clone <your-repo-url>
cd image-denoise-app
```

Or just download the folder.

### 2. Create Virtual Environment & Install
```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**GPU users (RTX 4090, DGX, etc.):**  
PyTorch with CUDA should be installed automatically if your system supports it.  
If not, follow the official PyTorch install command for your CUDA version.

### 3. Run the App
```bash
python app.py
```

The app will open in your browser at **http://127.0.0.1:7860**

- Works completely offline after first launch
- Close the terminal to stop the app

## Hardware Recommendations

- **Recommended**: NVIDIA GPU with CUDA (RTX 4090 or better — inference is very fast)
- CPU fallback works but slower for large images / batch
- 8GB+ RAM recommended for comfortable batch processing

## Project Structure

```
image-denoise-app/
├── app.py              # Main Gradio application (UI + logic)
├── model.py            # PyTorch denoising model definition
├── utils.py            # Noise generation, metrics, helpers
├── requirements.txt
├── README.md
└── weights/            # (created automatically) — place .pth files here
```

## How to Use

### Denoise Real Photos (Real Camera Noise)
1. Go to **"Denoise Real Photos"** tab
2. Upload one or more noisy images (JPG/PNG)
3. Click **"Denoise Images"**
4. View results in the gallery
5. Download individual images or a ZIP of all results

### Test with Synthetic Noise + Metrics
1. Go to **"Test with Synthetic Noise"** tab
2. Upload a clean image
3. Choose noise type and strength
4. Click **"Add Noise"** → see noisy version
5. Click **"Denoise"** → see denoised + PSNR/SSIM scores
6. Great for understanding model performance

## Current Model

The app uses a **DnCNN-style residual convolutional network** (blind denoising).

- **v1**: Basic version (good starting point)
- Future versions will include models specifically trained on **real camera noise** (SIDD dataset, smartphone photos, etc.)

You can easily swap in better pre-trained weights or train your own (see `model.py`).

## Customization & Next Steps

Want to improve it?
- Replace the model in `model.py` with a stronger architecture or load real pre-trained weights
- Add your own training script
- Package as a standalone desktop app (PyInstaller, Briefcase, or Tauri + Python backend)

This project is designed to be **easy to extend** while staying fast to run locally.

## License & Credits

MIT (or your choice).  
Built as a learning + portfolio project with product ambitions.

Enjoy reducing noise! 📸✨

If you have questions or want to contribute features, open an issue or reach out.
