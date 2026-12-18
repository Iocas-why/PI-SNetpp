"""Data and shallow-water residual losses used by the two training stages."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

import cfg


def masked_data_loss(
    prediction: torch.Tensor, target: torch.Tensor, wet_mask: torch.Tensor
) -> torch.Tensor:
    """Compute Eq. (8), the equal-weight MSE over surge and both currents."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target tensors must have equal shapes")
    mask = wet_mask.to(dtype=prediction.dtype).unsqueeze(1)
    channel_count = prediction.shape[1]
    denominator = (mask.sum() * channel_count).clamp_min(1.0)
    return ((prediction - target).square() * mask).sum() / denominator


class RKGMGradient:
    """Cache a second-order, kernel-weighted local gradient on wet grid cells."""

    def __init__(self, neighbors: int = cfg.RKGM_NEIGHBORS) -> None:
        self.neighbor_count = neighbors
        self.ready = False

    def _build(self, longitude: torch.Tensor, latitude: torch.Tensor, mask: torch.Tensor) -> None:
        device = longitude.device
        wet_indices = torch.nonzero(mask.reshape(-1) > 0, as_tuple=False).squeeze(1)
        if wet_indices.numel() < 6:
            raise ValueError("RKGM requires at least six wet grid cells")

        lon = longitude.reshape(-1)[wet_indices]
        lat = latitude.reshape(-1)[wet_indices]
        lon_radians = torch.deg2rad(lon)
        lat_radians = torch.deg2rad(lat)
        mean_latitude = lat_radians.mean()
        radius_earth = cfg.EARTH_RADIUS_M
        coordinates = torch.stack(
            (
                radius_earth * torch.cos(mean_latitude) * lon_radians,
                radius_earth * lat_radians,
            ),
            dim=1,
        )
        coordinate_array = coordinates.detach().cpu().numpy()
        neighbor_count = min(self.neighbor_count, int(wet_indices.numel()))
        if neighbor_count < 6:
            raise ValueError("RKGM requires six or more neighboring wet grid cells")
        _, neighbor_indices = cKDTree(coordinate_array).query(
            coordinate_array, k=neighbor_count
        )
        neighbor_indices = torch.as_tensor(
            neighbor_indices, dtype=torch.long, device=device
        )
        neighbor_coordinates = coordinates[neighbor_indices]
        displacement = neighbor_coordinates - coordinates[:, None, :]
        distances = torch.linalg.vector_norm(displacement, dim=-1)
        support_radius = distances.amax(dim=1).clamp_min(1e-6)
        smoothing_length = support_radius / 2.0
        normalized_radius = distances / smoothing_length[:, None]

        kernel_shape = torch.zeros_like(normalized_radius)
        inner = normalized_radius <= 1.0
        outer = (normalized_radius > 1.0) & (normalized_radius <= 2.0)
        q = normalized_radius
        kernel_shape[inner] = 1.0 - 1.5 * q[inner].square() + 0.75 * q[inner].pow(3)
        kernel_shape[outer] = 0.25 * (2.0 - q[outer]).pow(3)
        kernel = (10.0 / (7.0 * math.pi * smoothing_length[:, None].square())) * kernel_shape

        scaled = displacement / support_radius[:, None, None]
        dx = scaled[..., 0]
        dy = scaled[..., 1]
        # The basis reproduces a quadratic surface at each wet grid point.
        basis = torch.stack(
            (torch.ones_like(dx), dx, dy, dx.square(), dx * dy, dy.square()), dim=-1
        ).double()
        weights = kernel.double()
        moment = torch.einsum("nki,nkj,nk->nij", basis, basis, weights)
        regularizer = 1e-12 * torch.eye(6, dtype=torch.float64, device=device)
        moment = moment + regularizer.unsqueeze(0)
        weighted_basis = basis.transpose(1, 2) * weights.unsqueeze(1)
        coefficients = torch.linalg.solve(moment, weighted_basis)
        gradient_x = (coefficients[:, 1] / support_radius.double()[:, None]).float()
        gradient_y = (coefficients[:, 2] / support_radius.double()[:, None]).float()

        self.wet_indices = wet_indices
        self.neighbor_indices = neighbor_indices
        self.gradient_x = gradient_x
        self.gradient_y = gradient_y
        self.grid_shape = tuple(mask.shape)
        self.ready = True

    def gradient(
        self, field: torch.Tensor, longitude: torch.Tensor, latitude: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local RKGM derivatives in metres on the wet-cell grid."""
        if not self.ready:
            self._build(longitude[0], latitude[0], mask[0])
        batch, height, width = field.shape
        if (height, width) != self.grid_shape:
            raise ValueError("Grid dimensions changed after RKGM geometry initialization")
        flat = field.reshape(batch, -1)
        wet_values = flat[:, self.wet_indices]
        neighbor_values = wet_values[:, self.neighbor_indices]
        gradient_x = (neighbor_values * self.gradient_x.unsqueeze(0)).sum(dim=-1)
        gradient_y = (neighbor_values * self.gradient_y.unsqueeze(0)).sum(dim=-1)
        full_x = field.new_zeros((batch, height * width))
        full_y = field.new_zeros((batch, height * width))
        full_x[:, self.wet_indices] = gradient_x
        full_y[:, self.wet_indices] = gradient_y
        return full_x.reshape(batch, height, width), full_y.reshape(batch, height, width)


class PhysicsInformedLoss(nn.Module):
    """Composite objective from Eqs. (8)-(16) with shallow-water residuals."""

    def __init__(self) -> None:
        super().__init__()
        self.gradient = RKGMGradient()

    @staticmethod
    def _wind_stress(wind_u: torch.Tensor, wind_v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        speed = torch.sqrt(wind_u.square() + wind_v.square() + 1e-12)
        drag = torch.where(
            speed > 7.5,
            (0.75 + 0.067 * speed) * 1e-3,
            torch.full_like(speed, 1.2875e-3),
        ).clamp(5e-4, 3.5e-3)
        return cfg.AIR_DENSITY * drag * speed * wind_u, cfg.AIR_DENSITY * drag * speed * wind_v

    def forward(
        self,
        prediction_normalized: torch.Tensor,
        target_normalized: torch.Tensor,
        previous_normalized: torch.Tensor,
        physical_fields: torch.Tensor,
        output_mean: torch.Tensor,
        output_std: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute standardized data MSE and physical-unit PDE residual losses."""
        mask = physical_fields[:, 0]
        data_loss = masked_data_loss(prediction_normalized, target_normalized, mask)
        target_mean = output_mean.view(1, -1, 1, 1)
        target_std = output_std.view(1, -1, 1, 1)
        prediction = prediction_normalized * target_std + target_mean
        previous = previous_normalized * target_std + target_mean

        depth = physical_fields[:, 1]
        longitude = physical_fields[:, 2]
        latitude = physical_fields[:, 3]
        pressure = physical_fields[:, 4]
        wind_u = physical_fields[:, 5]
        wind_v = physical_fields[:, 6]
        wave_x = physical_fields[:, 7]
        wave_y = physical_fields[:, 8]
        eta, velocity_u, velocity_v = prediction.unbind(dim=1)
        eta_previous, velocity_u_previous, velocity_v_previous = previous.unbind(dim=1)
        total_depth = (depth + eta).clamp_min(0.1)
        time_step = cfg.TIME_STEP_SECONDS
        eta_t = (eta - eta_previous) / time_step
        velocity_u_t = (velocity_u - velocity_u_previous) / time_step
        velocity_v_t = (velocity_v - velocity_v_previous) / time_step

        eta_x, eta_y = self.gradient.gradient(eta, longitude, latitude, mask)
        velocity_u_x, velocity_u_y = self.gradient.gradient(
            velocity_u, longitude, latitude, mask
        )
        velocity_v_x, velocity_v_y = self.gradient.gradient(
            velocity_v, longitude, latitude, mask
        )
        flux_x_x, _ = self.gradient.gradient(
            total_depth * velocity_u, longitude, latitude, mask
        )
        _, flux_y_y = self.gradient.gradient(
            total_depth * velocity_v, longitude, latitude, mask
        )
        pressure_x, pressure_y = self.gradient.gradient(
            pressure, longitude, latitude, mask
        )

        coriolis = 2.0 * cfg.ROTATION_RATE * torch.sin(torch.deg2rad(latitude))
        speed = torch.sqrt(velocity_u.square() + velocity_v.square() + 1e-12)
        manning = cfg.DEPTH_ROUGHNESS_MANNING
        chezy = depth.clamp_min(0.1).pow(1.0 / 6.0) / manning
        friction = cfg.GRAVITY * speed / (chezy.square() * total_depth)
        stress_x, stress_y = self._wind_stress(wind_u, wind_v)
        momentum_x = (
            velocity_u_t
            + velocity_u * velocity_u_x
            + velocity_v * velocity_u_y
            - coriolis * velocity_v
            + cfg.GRAVITY * eta_x
            + pressure_x / cfg.WATER_DENSITY
            + friction * velocity_u
            - (stress_x + wave_x) / (cfg.WATER_DENSITY * total_depth)
        )
        momentum_y = (
            velocity_v_t
            + velocity_u * velocity_v_x
            + velocity_v * velocity_v_y
            + coriolis * velocity_u
            + cfg.GRAVITY * eta_y
            + pressure_y / cfg.WATER_DENSITY
            + friction * velocity_v
            - (stress_y + wave_y) / (cfg.WATER_DENSITY * total_depth)
        )
        continuity = eta_t + flux_x_x + flux_y_y

        wet = mask.to(dtype=prediction.dtype)
        wet_count = wet.sum().clamp_min(1.0)
        continuity_loss = 1e3 * (continuity.square() * wet).sum() / wet_count
        momentum_x_loss = (10.0**3.5) * (momentum_x.square() * wet).sum() / wet_count
        momentum_y_loss = (10.0**3.5) * (momentum_y.square() * wet).sum() / wet_count

        component_losses = torch.stack(
            (data_loss, continuity_loss, momentum_x_loss, momentum_y_loss)
        )
        weights = (component_losses / component_losses.sum().clamp_min(1e-12)).detach()
        total_loss = (weights * component_losses).sum()
        return {
            "total": total_loss,
            "data": data_loss,
            "continuity": continuity_loss,
            "momentum_x": momentum_x_loss,
            "momentum_y": momentum_y_loss,
        }
