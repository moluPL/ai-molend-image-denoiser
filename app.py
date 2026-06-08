"""
AI Image Noise Reduction App
Main Gradio application — Python + Gradio + PyTorch

Run with: python app.py
"""

import gradio as gr
import numpy as np
import torch
import cv2
from PIL import Image
import os
from pathlib import Path
from typing import List, Tuple, Optional
import time

from model import DnCNN, load_model
from utils import (
    add_synthetic_noise,
    calculate_psnr,
    calculate_ssim,
    process_single_image,
    create_zip_from_images,
    get_device_info,
    numpy_to_torch,
    torch_to_numpy,
)

# ====================== CONFIG ======================
APP_TITLE = "🧹 KMolend AI Image Noise Reduction"
APP_DESCRIPTION = """
Reduce noise in your photos using AI. Works great on real camera images (phones, low-light) and supports synthetic noise testing with metrics.
Built for learning, portfolio, and local use on powerful GPUs like RTX 4090.
"""
THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)

# Create weights directory
WEIGHTS_DIR = Path("weights")
WEIGHTS_DIR.mkdir(exist_ok=True)

# ====================== MODEL LOADING ======================
device, device_info = get_device_info()

# For v1 we use a strong traditional baseline (fastNlMeans) so the app is immediately useful.
# Later we will replace this with the real DnCNN model once good weights are available.
USE_DEEP_LEARNING = False  # Set to True after loading good weights

model = None
if USE_DEEP_LEARNING:
    model = load_model(weights_path=None, device=device)  # Change to real .pth path later


def denoise_image(image: np.ndarray) -> np.ndarray:
    """
    Core denoising function.
    Currently uses OpenCV fastNlMeansDenoisingColored (excellent traditional baseline for real camera noise).
    TODO: Replace with model(image) when we have trained / loaded weights.
    """
    if image is None:
        return None

    # Ensure RGB
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] == 4:
        image = image[:, :, :3]

    if USE_DEEP_LEARNING and model is not None:
        # Deep learning path (will be activated later)
        denoised = process_single_image(model, image, device)
        return denoised
    else:
        # Strong traditional baseline — very good for real camera noise
        # Parameters tuned for natural photos
        denoised = cv2.fastNlMeansDenoisingColored(
            image,
            None,
            h=10,              # filter strength for luminance
            hColor=10,         # filter strength for color
            templateWindowSize=7,
            searchWindowSize=21
        )
        return denoised


# ====================== UI HELPER FUNCTIONS ======================
def process_real_photos(files: List[gr.File]) -> Tuple[List[np.ndarray], str]:
    """Process one or multiple uploaded images for real photo denoising"""
    if not files:
        return [], "Please upload at least one image."

    results = []
    filenames = []
    start = time.time()

    for file in files:
        try:
            img = Image.open(file.name).convert("RGB")
            img_array = np.array(img)
            denoised = denoise_image(img_array)
            results.append(denoised)
            # Keep original filename
            base = Path(file.name).stem
            filenames.append(f"{base}_denoised.png")
        except Exception as e:
            print(f"Error processing {file.name}: {e}")

    elapsed = time.time() - start
    status = f"✅ Processed {len(results)} image(s) in {elapsed:.2f}s on {device_info.split('(')[0].strip()}"

    return results, status


def create_download_zip(results: List[np.ndarray], original_files: List[gr.File]) -> Optional[bytes]:
    """Create downloadable ZIP for batch results"""
    if not results:
        return None
    filenames = [f"{Path(f.name).stem}_denoised.png" for f in original_files]
    return create_zip_from_images(results, filenames)


def process_synthetic_test(
    clean_image: np.ndarray,
    noise_type: str,
    intensity: float
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Add synthetic noise + denoise + compute metrics"""
    if clean_image is None:
        return None, None, "Please upload a clean image first."

    # Add noise
    noisy = add_synthetic_noise(clean_image, noise_type, intensity)

    # Denoise
    denoised = denoise_image(noisy)

    # Metrics (only possible because we have ground truth)
    psnr_noisy = calculate_psnr(clean_image, noisy)
    psnr_denoised = calculate_psnr(clean_image, denoised)
    ssim_noisy = calculate_ssim(clean_image, noisy)
    ssim_denoised = calculate_ssim(clean_image, denoised)

    metrics_text = f"""
### 📊 Quality Metrics (higher is better)

| Metric       | Noisy Image      | Denoised Image     | Improvement      |
|--------------|------------------|--------------------|------------------|
| **PSNR**     | {psnr_noisy:.2f} dB     | **{psnr_denoised:.2f} dB**     | +{psnr_denoised - psnr_noisy:.2f} dB      |
| **SSIM**     | {ssim_noisy:.4f}        | **{ssim_denoised:.4f}**        | +{ssim_denoised - ssim_noisy:.4f}         |

**Noise type:** {noise_type} &nbsp;&nbsp;|&nbsp;&nbsp; **Intensity:** {intensity}
"""

    return noisy, denoised, metrics_text


# ====================== GRADIO INTERFACE ======================
with gr.Blocks(title=APP_TITLE, theme=THEME, css="""
    .gradio-container { max-width: 1200px !important; }
    .metric-box { background: #1f2937; padding: 12px; border-radius: 8px; }
""") as demo:

    # Header
    gr.Markdown(f"# {APP_TITLE}")
    gr.Markdown(APP_DESCRIPTION)

    # Device info
    gr.Markdown(f"**{device_info}**")

    with gr.Tabs():
        # ========== TAB 1: Real Photos ==========
        with gr.TabItem("📸 Denoise Real Photos (Real Camera Noise)"):
            gr.Markdown("""
            Upload photos taken with real cameras (especially phones in low light). 
            The app reduces noise while preserving details and colors.
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    real_input = gr.File(
                        label="Upload Image(s) — JPG or PNG",
                        file_types=["image"],
                        file_count="multiple",
                        height=200
                    )
                    real_process_btn = gr.Button("🧹 Denoise Images", variant="primary", size="lg")

                with gr.Column(scale=2):
                    real_status = gr.Textbox(label="Status", interactive=False)
                    real_gallery = gr.Gallery(
                        label="Denoised Results",
                        columns=3,
                        height=400,
                        object_fit="contain",
                        show_label=True
                    )
                    real_download_btn = gr.Button("📥 Download All as ZIP", variant="secondary")
                    real_zip_file = gr.File(label="Download ZIP", visible=False)

            real_process_btn.click(
                fn=process_real_photos,
                inputs=[real_input],
                outputs=[real_gallery, real_status]
            )

            real_download_btn.click(
                fn=create_download_zip,
                inputs=[real_gallery, real_input],
                outputs=[real_zip_file]
            ).then(
                lambda: gr.update(visible=True),
                outputs=[real_zip_file]
            )

            gr.Markdown("""
            **Tips for best results with real camera noise:**
            - Works especially well on smartphone photos taken in low light or high ISO
            - Try photos with visible grain/noise
            - Current version uses a strong traditional algorithm (very effective). 
              Next version will use a specialized deep learning model trained on real camera noise datasets.
            """)

        # ========== TAB 2: Synthetic Testing ==========
        with gr.TabItem("🧪 Test with Synthetic Noise + Metrics"):
            gr.Markdown("""
            Upload a clean image, add controlled synthetic noise, then denoise it.
            See **quantitative metrics** (PSNR & SSIM) to understand how well the method performs.
            Perfect for learning and comparing different noise types.
            """)

            with gr.Row():
                with gr.Column(scale=1):
                    clean_input = gr.Image(
                        label="Upload Clean Image",
                        type="numpy",
                        height=300
                    )
                    noise_type = gr.Dropdown(
                        choices=["gaussian", "poisson", "salt_pepper", "speckle"],
                        value="gaussian",
                        label="Noise Type"
                    )
                    intensity = gr.Slider(
                        minimum=5, maximum=50, step=1, value=25,
                        label="Noise Intensity / Strength"
                    )
                    add_noise_btn = gr.Button("➕ Add Noise", variant="secondary")
                    denoise_btn = gr.Button("🧹 Denoise", variant="primary", size="lg")

                with gr.Column(scale=2):
                    with gr.Row():
                        noisy_output = gr.Image(label="Noisy Version", type="numpy", height=280)
                        denoised_output = gr.Image(label="Denoised Result", type="numpy", height=280)

                    metrics_output = gr.Markdown(
                        label="Quality Metrics",
                        value="Upload an image and click **Add Noise** then **Denoise** to see metrics here."
                    )

            add_noise_btn.click(
                fn=add_synthetic_noise,
                inputs=[clean_input, noise_type, intensity],
                outputs=[noisy_output]
            )

            denoise_btn.click(
                fn=process_synthetic_test,
                inputs=[clean_input, noise_type, intensity],
                outputs=[noisy_output, denoised_output, metrics_output]
            )

            gr.Markdown("""
            **How to interpret the metrics:**
            - **PSNR** (Peak Signal-to-Noise Ratio): Higher = better fidelity (typical good values > 30 dB)
            - **SSIM** (Structural Similarity): Closer to 1.0 = better structural preservation
            - The improvement columns show how much the denoiser helped.
            """)

    # Footer
    gr.Markdown("---")
    gr.Markdown("""
    **v1.0** — Fast local AI denoising app • Built with PyTorch + Gradio • 
    RTX 4090 / DGX ready • Next: Real deep learning model + custom training
    """)

# ====================== LAUNCH ======================
if __name__ == "__main__":
    print("=" * 60)
    print("🚀 Starting AI Image Noise Reduction App")
    print(f"Device: {device_info}")
    print("=" * 60)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,           # Set True only if you want a temporary public link
        inbrowser=True,        # Automatically open browser
        show_error=True
    )
