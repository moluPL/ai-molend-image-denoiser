"""
Utility functions for the AI Image Denoising App
- Noise generation (synthetic)
- Image conversion (numpy <-> torch)
- Metrics (PSNR, SSIM)
- Batch processing helpers
"""

import numpy as np
import torch
import cv2
from PIL import Image
from typing import Tuple, List, Optional
import io
import zipfile


def numpy_to_torch(img: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert HWC numpy uint8 [0-255] to CHW float tensor [0-1] on device"""
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    tensor = torch.from_numpy(img).unsqueeze(0).to(device)
    return tensor


def torch_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert CHW float tensor [0-1] back to HWC numpy uint8 [0-255]"""
    tensor = tensor.squeeze(0).cpu().clamp(0, 1)
    img = tensor.permute(1, 2, 0).numpy()
    img = (img * 255.0).astype(np.uint8)
    return img


def add_synthetic_noise(
    clean_img: np.ndarray,
    noise_type: str = "gaussian",
    intensity: float = 25.0
) -> np.ndarray:
    """
    Add synthetic noise to a clean image.
    intensity: for Gaussian it's sigma (0-50 recommended), for others scaled accordingly.
    """
    img = clean_img.astype(np.float32) / 255.0
    h, w, c = img.shape

    if noise_type == "gaussian":
        noise = np.random.normal(0, intensity / 255.0, img.shape)
        noisy = np.clip(img + noise, 0, 1)

    elif noise_type == "poisson":
        # Approximate Poisson noise (common in real sensors)
        scale = intensity / 10.0
        noisy = np.random.poisson(img * 255.0 * scale) / (255.0 * scale)
        noisy = np.clip(noisy, 0, 1)

    elif noise_type == "salt_pepper":
        prob = intensity / 100.0
        noisy = img.copy()
        # Salt
        salt = np.random.random(img.shape) < prob / 2
        noisy[salt] = 1.0
        # Pepper
        pepper = np.random.random(img.shape) < prob / 2
        noisy[pepper] = 0.0

    elif noise_type == "speckle":
        noise = np.random.normal(0, intensity / 255.0, img.shape)
        noisy = np.clip(img + img * noise, 0, 1)

    else:
        noisy = img

    return (noisy * 255).astype(np.uint8)


def calculate_psnr(clean: np.ndarray, denoised: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio (higher is better)"""
    mse = np.mean((clean.astype(np.float64) - denoised.astype(np.float64)) ** 2)
    if mse == 0:
        return 100.0
    return 20 * np.log10(max_val / np.sqrt(mse))


def calculate_ssim(clean: np.ndarray, denoised: np.ndarray, window_size: int = 11, sigma: float = 1.5) -> float:
    """
    Structural Similarity Index (SSIM) - higher is better (0 to 1).
    Lightweight numpy implementation (no opencv-contrib needed).
    """
    clean = clean.astype(np.float64)
    denoised = denoised.astype(np.float64)

    if clean.ndim == 3:
        clean = np.mean(clean, axis=2)
    if denoised.ndim == 3:
        denoised = np.mean(denoised, axis=2)

    # Constants
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    # Gaussian window
    from scipy.ndimage import gaussian_filter
    mu1 = gaussian_filter(clean, sigma=sigma)
    mu2 = gaussian_filter(denoised, sigma=sigma)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = gaussian_filter(clean ** 2, sigma=sigma) - mu1_sq
    sigma2_sq = gaussian_filter(denoised ** 2, sigma=sigma) - mu2_sq
    sigma12 = gaussian_filter(clean * denoised, sigma=sigma) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    return float(np.mean(ssim_map))


def process_single_image(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device
) -> np.ndarray:
    """Run the model on a single image and return denoised numpy array"""
    model.eval()
    with torch.no_grad():
        input_tensor = numpy_to_torch(image, device)
        output_tensor = model(input_tensor)
        denoised = torch_to_numpy(output_tensor)
    return denoised


def create_zip_from_images(images: List[np.ndarray], filenames: List[str]) -> bytes:
    """Create an in-memory ZIP file containing multiple images"""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for img_array, fname in zip(images, filenames):
            img = Image.fromarray(img_array)
            img_bytes = io.BytesIO()
            img.save(img_bytes, format="PNG")
            zip_file.writestr(fname, img_bytes.getvalue())
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


def get_device_info() -> Tuple[torch.device, str]:
    """Detect best available device and return nice string for UI"""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        return device, f"🚀 Using GPU: {gpu_name} (CUDA)"
    else:
        device = torch.device("cpu")
        return device, "⚠️ Using CPU (slower). For best performance use NVIDIA GPU with CUDA."
