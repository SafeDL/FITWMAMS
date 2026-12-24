"""Normalizing-flow model construction."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

from torch.nn import functional as F

from normalizing_flow import nflows
from normalizing_flow.nflows.distributions import StandardNormal
from normalizing_flow.nflows.flows import Flow
from normalizing_flow.nflows.neural_networks import ResidualNet
from normalizing_flow.nflows.transforms import (
    CompositeTransform,
    MaskedPiecewiseRationalQuadraticAutoregressiveTransform,
    PiecewiseRationalQuadraticCouplingTransform,
    ReversePermutation,
)
from normalizing_flow.nflows.utils.torchutils import create_alternating_binary_mask


def _check_backend(repo_root):
    """Check the configured repository's backend without changing the global import path."""
    expected = Path(repo_root) / "normalizing_flow/nflows/__init__.py"
    if expected.resolve() != Path(nflows.__file__).resolve():
        raise FileNotFoundError(f"Expected the bundled nflows backend at {expected}")


def build_maf_flow(
    *,
    num_features: int,
    context_features: int,
    model_cfg: dict[str, Any],
    repo_root: str | Path,
):
    _check_backend(repo_root)
    layers = []
    for _ in range(int(model_cfg["num_layers"])):
        layers.append(
            MaskedPiecewiseRationalQuadraticAutoregressiveTransform(
                features=int(num_features),
                hidden_features=int(model_cfg["hidden_features"]),
                context_features=int(context_features),
                num_bins=int(model_cfg["num_bins"]),
                tails="linear",
                tail_bound=float(model_cfg["tail_bound"]),
                num_blocks=int(model_cfg["num_blocks"]),
                use_residual_blocks=True,
                random_mask=False,
                activation=F.relu,
                dropout_probability=float(model_cfg["dropout_probability"]),
                use_batch_norm=False,
            )
        )
        layers.append(ReversePermutation(features=int(num_features)))
    transform = CompositeTransform(layers)
    distribution = StandardNormal([int(num_features)])
    return Flow(transform=transform, distribution=distribution)


def build_coupling_flow(num_features, context_features, repo_root, *, widths=(128,) * 6):
    """Alternating conditional spline couplings for joint state and soft-plan features."""
    _check_backend(repo_root)
    layers = []
    for i, width in enumerate(widths):
        net = partial(
            ResidualNet,
            hidden_features=width,
            context_features=context_features,
            num_blocks=2,
            activation=F.silu,
        )
        layers.append(
            PiecewiseRationalQuadraticCouplingTransform(
                create_alternating_binary_mask(num_features, even=(i % 2 == 0)),
                net,
                num_bins=8,
                tails="linear",
                tail_bound=5.0,
            )
        )
    return Flow(CompositeTransform(layers), StandardNormal([num_features]))
