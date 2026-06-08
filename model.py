"""
DnCNN-style Blind Image Denoising Model
A classic yet effective residual convolutional network for image noise reduction.
"""

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """
    DnCNN architecture for blind Gaussian / general denoising.
    Predicts the residual noise and subtracts it from the input.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, num_layers: int = 17, features: int = 64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        layers = []

        # First layer: Conv + ReLU
        layers.append(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False)
        )
        layers.append(nn.ReLU(inplace=True))

        # Middle layers: Conv + BN + ReLU
        for _ in range(num_layers - 2):
            layers.append(
                nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False)
            )
            layers.append(nn.BatchNorm2d(features))
            layers.append(nn.ReLU(inplace=True))

        # Last layer: Conv (no activation, predicts residual)
        layers.append(
            nn.Conv2d(features, out_channels, kernel_size=3, padding=1, bias=False)
        )

        self.dncnn = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: input noisy image → output denoised image
        """
        residual = self.dncnn(x)
        # Residual learning: denoised = noisy - predicted_noise
        return x - residual

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


def load_model(weights_path: str = None, device: torch.device = None) -> DnCNN:
    """
    Load the denoising model.
    If weights_path is provided and exists, load it. Otherwise return randomly initialized model.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DnCNN().to(device)

    if weights_path is not None:
        try:
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            print(f"[INFO] Loaded pre-trained weights from {weights_path}")
        except FileNotFoundError:
            print(f"[WARNING] Weights file not found at {weights_path}. Using random initialization.")
        except Exception as e:
            print(f"[WARNING] Could not load weights: {e}. Using random initialization.")

    model.eval()
    return model


if __name__ == "__main__":
    # Quick test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device=device)
    dummy_input = torch.randn(1, 3, 256, 256).to(device)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Model loaded successfully on {device}")
    print(f"Input shape: {dummy_input.shape} → Output shape: {output.shape}")
