"""PI-SNet++: a Fourier-enabled, attention-augmented 3-D U-Net++."""
import torch
from torch import nn

from modules.cbam import CBAM3D
from modules.spectralconv import SpectralConv1d
from modules.switchnorm import SwitchNorm3d


class RefineBlock3D(nn.Module):
    """Refine a dense skip feature with a residual 3-D convolution block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 1)
        self.layers = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=3, padding=1, bias=False),
            SwitchNorm3d(hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=False),
            SwitchNorm3d(channels),
        )
        self.activation = nn.SiLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.activation(value + self.layers(value))


class Pred_model(nn.Module):
    """Map 24-hour atmospheric/tidal fields and static context to surge/current."""

    def __init__(
        self,
        input_size: tuple[int, int, int, int],
        out_chans: int = 3,
        filter_start: int = 32,
        reduction: int = 8,
        dropout_prob: float = 0.2,
        context_channels: int = 4,
    ) -> None:
        super().__init__()
        forcing_channels, time_steps, _, _ = input_size
        self.time_steps = time_steps
        widths = [filter_start * (2**level) for level in range(4)]
        input_channels = forcing_channels + context_channels

        # The Fourier branch processes all one-sided modes of the hourly sequence.
        self.fourier = SpectralConv1d(
            input_channels, filter_start, modes=time_steps // 2 + 1
        )
        self.local_projection = nn.Conv3d(input_channels, filter_start, kernel_size=1)
        self.stem_norm = SwitchNorm3d(filter_start)
        self.stem_activation = nn.SiLU()

        self.encoder_0 = self._conv_block(filter_start, widths[0], dropout_prob)
        self.down_1 = self._conv_block(widths[0], widths[0], dropout_prob, stride=2)
        self.encoder_1 = self._conv_block(widths[0], widths[1], dropout_prob)
        self.down_2 = self._conv_block(widths[1], widths[1], dropout_prob, stride=2)
        self.encoder_2 = self._conv_block(widths[1], widths[2], dropout_prob)
        self.down_3 = self._conv_block(widths[2], widths[2], dropout_prob, stride=2)
        self.encoder_3 = self._conv_block(widths[2], widths[3], dropout_prob)

        self.up_2_1 = self._up_block(widths[3], widths[2])
        self.node_2_1 = self._dense_node(widths[2] * 2, widths[2], dropout_prob)
        self.up_1_1 = self._up_block(widths[2], widths[1])
        self.node_1_1 = self._dense_node(widths[1] * 2, widths[1], dropout_prob)
        self.up_1_2 = self._up_block(widths[2], widths[1])
        self.node_1_2 = self._dense_node(widths[1] * 3, widths[1], dropout_prob)
        self.up_0_1 = self._up_block(widths[1], widths[0])
        self.node_0_1 = self._dense_node(widths[0] * 2, widths[0], dropout_prob)
        self.up_0_2 = self._up_block(widths[1], widths[0])
        self.node_0_2 = self._dense_node(widths[0] * 3, widths[0], dropout_prob)
        self.up_0_3 = self._up_block(widths[1], widths[0])
        self.node_0_3 = self._dense_node(widths[0] * 4, widths[0], dropout_prob)

        self.attention_0 = CBAM3D(widths[0], reduction, kernel_size=7)
        self.attention_1 = CBAM3D(widths[1], reduction, kernel_size=5)
        self.output_reduce = nn.Sequential(
            nn.Conv3d(widths[0], 64, kernel_size=(time_steps, 1, 1)),
            SwitchNorm3d(64),
            nn.SiLU(),
        )
        self.output_projection = nn.Conv3d(64, out_chans, kernel_size=1)

    @staticmethod
    def _conv_block(
        in_channels: int,
        out_channels: int,
        dropout: float,
        stride: int = 1,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                bias=False,
            ),
            SwitchNorm3d(out_channels),
            nn.Dropout3d(dropout),
            nn.SiLU(),
        )

    @staticmethod
    def _up_block(in_channels: int, out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.SiLU(),
        )

    @classmethod
    def _dense_node(
        cls, in_channels: int, out_channels: int, dropout: float
    ) -> nn.Sequential:
        return nn.Sequential(
            cls._conv_block(in_channels, out_channels, dropout),
            RefineBlock3D(out_channels),
        )

    @staticmethod
    def _concatenate(*features: torch.Tensor) -> torch.Tensor:
        reference_shape = features[0].shape[2:]
        aligned = [
            feature
            if feature.shape[2:] == reference_shape
            else nn.functional.interpolate(
                feature, size=reference_shape, mode="trilinear", align_corners=False
            )
            for feature in features
        ]
        return torch.cat(aligned, dim=1)

    def forward(self, forcing: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return final-hour standardized surge and depth-averaged currents."""
        if forcing.ndim != 5 or context.ndim != 5:
            raise ValueError("forcing and context must be 5-D batched spatiotemporal tensors")
        forcing = forcing.permute(0, 2, 1, 3, 4).contiguous()
        if forcing.shape[2] != self.time_steps:
            raise ValueError(
                f"Expected {self.time_steps} input hours, got {forcing.shape[2]}"
            )
        value = torch.cat((forcing, context), dim=1)
        value = self.stem_activation(self.stem_norm(self.fourier(value) + self.local_projection(value)))

        node_0_0 = self.encoder_0(value)
        node_1_0 = self.encoder_1(self.down_1(node_0_0))
        node_2_0 = self.encoder_2(self.down_2(node_1_0))
        node_3_0 = self.encoder_3(self.down_3(node_2_0))

        node_2_1 = self.node_2_1(
            self._concatenate(self.up_2_1(node_3_0), node_2_0)
        )
        node_1_1 = self.node_1_1(
            self._concatenate(self.up_1_1(node_2_0), self.attention_1(node_1_0))
        )
        node_1_2 = self.node_1_2(
            self._concatenate(
                self.up_1_2(node_2_1),
                self.attention_1(node_1_0),
                self.attention_1(node_1_1),
            )
        )
        node_0_1 = self.node_0_1(
            self._concatenate(self.up_0_1(node_1_0), self.attention_0(node_0_0))
        )
        node_0_2 = self.node_0_2(
            self._concatenate(
                self.up_0_2(node_1_1),
                self.attention_0(node_0_0),
                self.attention_0(node_0_1),
            )
        )
        node_0_3 = self.node_0_3(
            self._concatenate(
                self.up_0_3(node_1_2),
                self.attention_0(node_0_0),
                self.attention_0(node_0_1),
                self.attention_0(node_0_2),
            )
        )
        prediction = self.output_projection(self.output_reduce(node_0_3))
        return prediction.squeeze(2)
