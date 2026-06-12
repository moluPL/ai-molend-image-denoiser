"""
AI Image Noise Reduction App v4.3
Before/After Comparison Slider
"""

import gradio as gr
import numpy as np
import torch
import cv2
from PIL import Image
from pathlib import Path
import time
import base64
import io
import uuid

from model import DnCNN, load_model
from utils import (
    add_synthetic_noise,
    calculate_psnr,
    calculate_ssim,
    process_single_image,
    create_zip_from_images,
    get_device_info,
)

import rawpy
import imageio

# ====================== CONFIG ======================
APP_TITLE = "🧹 AI Image Noise Reduction"
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")

COMPARISON_SLIDER_HEAD = """
<script>
(() => {
  if (window.__denoiseComparisonSliderReady) return;
  window.__denoiseComparisonSliderReady = true;

  const updateSlider = (input, clientX) => {
    const root = input.closest("[data-denoise-comparison]");
    const frame = input.closest("[data-denoise-comparison-frame]");
    if (!root || !frame) return;

    if (Number.isFinite(clientX)) {
      const rect = frame.getBoundingClientRect();
      const nextValue = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
      input.value = String(Math.round(nextValue));
    }

    root.style.setProperty("--split", input.value + "%");
    const label = root.querySelector("[data-denoise-comparison-value]");
    if (label) label.textContent = input.value + "% denoised reveal";
  };

  const getRange = (target) => {
    if (!(target instanceof Element)) return null;
    return target.closest("[data-denoise-comparison-frame]")?.querySelector("[data-denoise-comparison-range]");
  };

  document.addEventListener("input", (event) => {
    const input = event.target instanceof Element
      ? event.target.closest("[data-denoise-comparison-range]")
      : null;
    if (input) updateSlider(input);
  }, true);

  document.addEventListener("pointerdown", (event) => {
    const input = getRange(event.target);
    if (!input) return;
    input.setPointerCapture?.(event.pointerId);
    updateSlider(input, event.clientX);
  }, true);

  document.addEventListener("pointermove", (event) => {
    if (event.buttons !== 1) return;
    const input = getRange(event.target);
    if (input) updateSlider(input, event.clientX);
  }, true);
})();
</script>
"""

WEIGHTS_DIR = Path("weights")
WEIGHTS_DIR.mkdir(exist_ok=True)

device, device_info = get_device_info()

current_model = None
current_model_name = "Traditional (fastNlMeans)"

# ====================== RAW FILE SUPPORT ======================
def load_image(path: str) -> np.ndarray:
    ext = Path(path).suffix.lower()
    raw_extensions = {'.arw', '.cr2', '.cr3', '.nef', '.dng', '.raf', '.rw2', '.orf'}
    if ext in raw_extensions:
        try:
            with rawpy.imread(path) as raw:
                rgb = raw.postprocess(use_camera_wb=True, half_size=False, no_auto_bright=True)
            return rgb
        except Exception as e:
            raise ValueError(f"Failed to read raw file: {e}")
    else:
        return np.array(Image.open(path).convert("RGB"))

# ====================== MODEL FUNCTIONS ======================
def get_available_models():
    models = {"Traditional (fastNlMeans)": None}
    for pth_file in sorted(WEIGHTS_DIR.glob("*.pth")):
        models[pth_file.stem] = str(pth_file)
    return models

def download_from_custom_url(url: str, filename: str):
    if not url or not filename:
        return "❌ Please provide URL and filename"
    if not filename.endswith(".pth"):
        filename += ".pth"
    filepath = WEIGHTS_DIR / filename
    if filepath.exists():
        return f"✅ Already exists: {filename}"
    try:
        torch.hub.download_url_to_file(url, str(filepath), progress=True)
        return f"✅ Downloaded: {filename}"
    except Exception as e:
        return f"❌ Download failed: {str(e)}"

def download_model(model_key: str):
    if model_key == "RIDNet":
        return (
            "📥 RIDNet Instructions:\n\n"
            "1. Go to https://github.com/saeed-anwar/RIDNet\n"
            "2. Download from Google Drive\n"
            "3. Rename to RIDNet_Real.pth\n"
            "4. Put in weights/ folder\n"
            "5. Click Refresh"
        )
    return "Use Custom Download"

def download_using_kair():
    return (
        "📥 Download many models using KAIR:\n\n"
        "git clone https://github.com/cszn/KAIR.git\n"
        "cd KAIR\n"
        "python main_download_pretrained_models.py\n\n"
        "Copy .pth files from KAIR/model_zoo/ to weights/ folder."
    )

def load_selected_model(model_name: str):
    global current_model, current_model_name
    if model_name == "Traditional (fastNlMeans)":
        current_model = None
        current_model_name = model_name
        return f"✅ Using: {model_name}"
    model_path = get_available_models().get(model_name)
    if not model_path:
        return "❌ Model not found"
    try:
        current_model = load_model(weights_path=model_path, device=device)
        current_model_name = model_name
        return f"✅ Loaded: {model_name}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

def denoise_image(image: np.ndarray, strength: float = 1.0):
    if image is None:
        return None
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    if image.shape[2] == 4:
        image = image[:, :, :3]
    if current_model is None:
        h = max(3, int(3 + strength * 18))
        hColor = max(3, int(3 + strength * 15))
        denoised = cv2.fastNlMeansDenoisingColored(
            image, None, h=h, hColor=hColor, templateWindowSize=7, searchWindowSize=21
        )
    else:
        denoised = process_single_image(current_model, image, device)
    if strength < 1.0:
        denoised = cv2.addWeighted(image, 1 - strength, denoised, strength, 0)
    return denoised

# ====================== HELPER ======================
def ndarray_to_b64(arr: np.ndarray) -> str:
    if arr is None:
        return ""
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return "data:image/jpeg;base64," + b64

VIEWER_PLACEHOLDER = (
    "<div style='color:#888;font-family:sans-serif;text-align:center;"
    "padding:40px;background:#1a1a1a;border-radius:8px;'>"
    "Process an image to compare before and after denoising here.</div>"
)

# ====================== COMPARISON SLIDER VIEWER ======================
def _build_viewer_html(original: np.ndarray, denoised: np.ndarray) -> str:
    if original is None or denoised is None:
        return VIEWER_PLACEHOLDER

    before_src = ndarray_to_b64(original)
    after_src = ndarray_to_b64(denoised)
    uid = uuid.uuid4().hex[:8]
    height, width = original.shape[:2]
    aspect_ratio = f"{max(width, 1)} / {max(height, 1)}"

    wrapper_id = "cmp_" + uid
    value_id = "cmp_value_" + uid
    range_id = "cmp_range_" + uid
    slide_action = (
        "var root=document.getElementById('" + wrapper_id + "');"
        "var label=document.getElementById('" + value_id + "');"
        "if(root){root.style.setProperty('--split',this.value+'%');}"
        "if(label){label.textContent=this.value+'% denoised reveal';}"
    )

    html = (
        "<div id='" + wrapper_id + "' "
        "data-denoise-comparison "
        "style='--split:50%;font-family:system-ui,-apple-system,Segoe UI,sans-serif;"
        "width:100%;'>"

        "<div data-denoise-comparison-frame "
        "style='position:relative;width:100%;aspect-ratio:" + aspect_ratio + ";"
        "max-height:65vh;min-height:280px;background:#101216;border-radius:8px;"
        "overflow:hidden;box-shadow:inset 0 0 0 1px rgba(255,255,255,.08);"
        "touch-action:none;user-select:none;'>"

        "<div aria-label='Before denoising image' "
        "style='position:absolute;inset:0;background-image:url(\"" + before_src + "\");"
        "background-size:contain;background-position:center;background-repeat:no-repeat;'></div>"

        "<div aria-label='After denoising image' "
        "style='position:absolute;inset:0;background-image:url(\"" + after_src + "\");"
        "background-size:contain;background-position:center;background-repeat:no-repeat;"
        "clip-path:inset(0 calc(100% - var(--split)) 0 0);'></div>"

        "<div style='position:absolute;top:0;bottom:0;left:var(--split);"
        "width:2px;background:#fff;box-shadow:0 0 0 1px rgba(0,0,0,.25),0 0 16px rgba(0,0,0,.45);"
        "transform:translateX(-1px);pointer-events:none;'></div>"

        "<div style='position:absolute;left:var(--split);top:50%;transform:translate(-50%,-50%);"
        "width:42px;height:42px;border-radius:50%;background:#fff;color:#111;"
        "display:flex;align-items:center;justify-content:center;font-size:20px;font-weight:700;"
        "box-shadow:0 6px 18px rgba(0,0,0,.35);pointer-events:none;'>"
        "&#8596;</div>"

        "<div style='position:absolute;top:12px;left:12px;background:rgba(0,0,0,.65);"
        "color:#fff;font-size:12px;font-weight:700;padding:5px 9px;border-radius:6px;"
        "letter-spacing:.04em;'>BEFORE</div>"

        "<div style='position:absolute;top:12px;right:12px;background:rgba(0,0,0,.65);"
        "color:#fff;font-size:12px;font-weight:700;padding:5px 9px;border-radius:6px;"
        "letter-spacing:.04em;'>AFTER</div>"

        "<input id='" + range_id + "' data-denoise-comparison-range "
        "type='range' min='0' max='100' value='50' "
        "aria-label='Slide to reveal denoised image' "
        "oninput=\"" + slide_action + "\" "
        "onchange=\"" + slide_action + "\" "
        "style='position:absolute;inset:0;width:100%;height:100%;opacity:0;"
        "cursor:ew-resize;margin:0;'/>"
        "</div>"

        "<div style='display:flex;align-items:center;justify-content:space-between;"
        "gap:12px;padding:9px 4px 0;color:#4b5563;font-size:13px;'>"
        "<span>Original noise</span>"
        "<span id='" + value_id + "' data-denoise-comparison-value "
        "style='font-weight:700;color:#111827;'>50% denoised reveal</span>"
        "<span>Denoised result</span>"
        "</div>"

        "</div>"
    )
    return html


# ====================== PROCESSING ======================
def process_real_photos(files, strength):
    if not files:
        return [], VIEWER_PLACEHOLDER, "Please upload images."

    results = []
    first_original = None
    first_denoised = None
    start = time.time()

    for i, file in enumerate(files):
        try:
            original = load_image(file.name)
            denoised = denoise_image(original, strength)
            results.append(denoised)
            if i == 0:
                first_original = original
                first_denoised = denoised
        except Exception as e:
            print(f"Error processing {file.name}: {e}")

    elapsed = time.time() - start
    status = f"✅ Processed {len(files)} image(s) in {elapsed:.2f}s using {current_model_name}"
    return results, _build_viewer_html(first_original, first_denoised), status


def process_synthetic_test(clean_image, noise_type, intensity, strength):
    if clean_image is None:
        return None, None, VIEWER_PLACEHOLDER, "Upload a clean image first."

    noisy    = add_synthetic_noise(clean_image, noise_type, intensity)
    denoised = denoise_image(noisy, strength)

    psnr_n = calculate_psnr(clean_image, noisy)
    psnr_d = calculate_psnr(clean_image, denoised)
    ssim_n = calculate_ssim(clean_image, noisy)
    ssim_d = calculate_ssim(clean_image, denoised)

    metrics = (
        "### 📊 Quality Metrics\n\n"
        "| Metric | Noisy | Denoised | Improvement |\n"
        "|--------|-------|----------|-------------|\n"
        f"| **PSNR** | {psnr_n:.2f} dB | **{psnr_d:.2f} dB** | +{psnr_d - psnr_n:.2f} dB |\n"
        f"| **SSIM** | {ssim_n:.4f} | **{ssim_d:.4f}** | +{ssim_d - ssim_n:.4f} |\n\n"
        f"**Model:** {current_model_name} | **Strength:** {strength}"
    )
    return noisy, denoised, _build_viewer_html(noisy, denoised), metrics


# ====================== GRADIO UI ======================
with gr.Blocks(title=APP_TITLE, head=COMPARISON_SLIDER_HEAD) as demo:

    gr.Markdown(f"# {APP_TITLE}")
    gr.Markdown(
        "Before / After Comparison &nbsp;·&nbsp; "
        "**Drag the slider** to reveal denoising &nbsp;&middot;&nbsp; "
        "Supports Raw Files (.ARW, .CR2, etc.)"
    )

    with gr.Row():
        gr.Markdown(f"**{device_info}**")
        current_model_box = gr.Textbox(value=f"Current: {current_model_name}", interactive=False)

    with gr.Tabs():

        # ── Tab 1: Real Photos ──────────────────────────────────────────────
        with gr.TabItem("📸 Denoise Real Photos"):
            with gr.Row():
                with gr.Column(scale=1):
                    real_files    = gr.File(file_count="multiple", label="Upload Image(s) — including .ARW, .CR2, etc.")
                    real_strength = gr.Slider(0, 1, value=1.0, step=0.05, label="Denoising Strength")
                    real_btn      = gr.Button("🧹 Denoise", variant="primary", size="lg")
                with gr.Column(scale=2):
                    real_status  = gr.Textbox(label="Status")
                    real_gallery = gr.Gallery(label="Denoised Results", columns=2, height=300)

            gr.Markdown("### Image Comparison Slider")
            real_viewer = gr.HTML(value=VIEWER_PLACEHOLDER)

            real_btn.click(
                process_real_photos,
                inputs=[real_files, real_strength],
                outputs=[real_gallery, real_viewer, real_status]
            )

        # ── Tab 2: Synthetic Noise Test ─────────────────────────────────────
        with gr.TabItem("🧪 Synthetic Noise Test"):
            with gr.Row():
                with gr.Column(scale=1):
                    clean_img       = gr.Image(type="numpy", label="Clean Image")
                    noise_type      = gr.Dropdown(["gaussian", "poisson", "salt_pepper", "speckle"], value="gaussian")
                    noise_intensity = gr.Slider(5, 50, value=25, label="Noise Intensity")
                    synth_strength  = gr.Slider(0, 1, value=1.0, step=0.05, label="Denoising Strength")
                    denoise_btn     = gr.Button("🧹 Denoise", variant="primary")
                with gr.Column(scale=2):
                    noisy_out    = gr.Image(type="numpy", label="Noisy")
                    denoised_out = gr.Image(type="numpy", label="Denoised")
                    metrics_out  = gr.Markdown()

            gr.Markdown("### Image Comparison Slider")
            synth_viewer = gr.HTML(value=VIEWER_PLACEHOLDER)

            denoise_btn.click(
                process_synthetic_test,
                inputs=[clean_img, noise_type, noise_intensity, synth_strength],
                outputs=[noisy_out, denoised_out, synth_viewer, metrics_out]
            )

        # ── Tab 3: Model Management ─────────────────────────────────────────
        with gr.TabItem("⚙️ Model Management"):
            gr.Markdown("## Download & Manage Models")
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Bulk Download (Recommended)")
                    kair_btn = gr.Button("📥 Show KAIR Instructions", variant="secondary")
                    kair_out = gr.Textbox(lines=7)
                    gr.Markdown("### Custom Download")
                    url_input       = gr.Textbox(label="Direct .pth URL")
                    name_input      = gr.Textbox(label="Filename")
                    download_btn    = gr.Button("⬇️ Download", variant="primary")
                    download_status = gr.Textbox()
                with gr.Column():
                    gr.Markdown("### RIDNet (Best for Real Camera Noise)")
                    ridnet_btn = gr.Button("📥 RIDNet Instructions", variant="secondary")
                    ridnet_out = gr.Textbox(lines=5)
                    gr.Markdown("### Load Model")
                    model_dropdown = gr.Dropdown(choices=list(get_available_models().keys()), label="Available Models")
                    refresh_btn = gr.Button("🔄 Refresh")
                    load_btn    = gr.Button("✅ Load Selected Model", variant="primary")
                    load_status = gr.Textbox()

            kair_btn.click(download_using_kair, outputs=kair_out)
            ridnet_btn.click(lambda: download_model("RIDNet"), outputs=ridnet_out)
            download_btn.click(download_from_custom_url, [url_input, name_input], download_status)
            refresh_btn.click(
                lambda: gr.update(choices=list(get_available_models().keys())),
                outputs=model_dropdown
            )
            load_btn.click(load_selected_model, model_dropdown, load_status).then(
                lambda x: f"Current: {x}", model_dropdown, current_model_box
            )

    gr.Markdown(
        "v4.3 &nbsp;·&nbsp; Raw File Support (.ARW, .CR2, etc.) "
        "&nbsp;&middot;&nbsp; Before/After Denoising Slider"
    )

if __name__ == "__main__":
    print("🚀 Starting AI Image Noise Reduction App v4.3")
    print(device_info)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        show_error=True,
        theme=THEME
    )
