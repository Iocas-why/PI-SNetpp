"""Learned Fourier convolution over hourly input sequences."""
import torch
from torch import nn


class SpectralConv1d(nn.Module):
    """Apply a learned channel transform to the selected real-FFT modes."""

    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 0.01
        self.weight_real = nn.Parameter(
            torch.randn(in_channels, out_channels, modes) * scale
        )
        self.weight_imag = nn.Parameter(
            torch.randn(in_channels, out_channels, modes) * scale
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim != 5:
            raise ValueError("Fourier convolution expects (batch, channels, time, height, width)")
        batch, _, steps, height, width = value.shape
        spectrum = torch.fft.rfft(value, dim=2, norm="ortho")
        mode_count = min(self.modes, spectrum.shape[2])
        weights = torch.complex(
            self.weight_real[:, :, :mode_count], self.weight_imag[:, :, :mode_count]
        )
        transformed = torch.einsum(
            "bithw,iot->bothw", spectrum[:, :, :mode_count], weights
        )
        output_spectrum = torch.zeros(
            batch,
            self.out_channels,
            spectrum.shape[2],
            height,
            width,
            dtype=spectrum.dtype,
            device=value.device,
        )
        output_spectrum[:, :, :mode_count] = transformed
        return torch.fft.irfft(output_spectrum, n=steps, dim=2, norm="ortho")
