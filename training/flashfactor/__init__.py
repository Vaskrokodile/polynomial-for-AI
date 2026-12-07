"""FlashFactor v3 (Moonshot Edition): Zero-Materialization Subspace + Full-Rank Monarch + Polar Express."""

from .linear import FlashFactorLinear, FlashFactorLinearFn, replace_linear_with_flashfactor
from .monarch import (
    CrossLayerSpectralBridge,
    MonarchFactorLinear,
    MonarchOptimizer,
    choose_monarch_factors,
    replace_linear_with_monarch,
)
from .moonshots import FisherNullSpaceGuard, SpectralMDLRegularizer
from .optimizer import FlashFactorOptimizer
from .primitives import (
    POLAR_EXPRESS_4_COEFFS,
    batched_polar_express,
    cholesky_qr2,
    implicit_subspace_step,
    newton_schulz_polar,
)

__all__ = [
    "POLAR_EXPRESS_4_COEFFS",
    "CrossLayerSpectralBridge",
    "FisherNullSpaceGuard",
    "FlashFactorLinear",
    "FlashFactorLinearFn",
    "FlashFactorOptimizer",
    "MonarchFactorLinear",
    "MonarchOptimizer",
    "SpectralMDLRegularizer",
    "batched_polar_express",
    "cholesky_qr2",
    "choose_monarch_factors",
    "implicit_subspace_step",
    "newton_schulz_polar",
    "replace_linear_with_flashfactor",
    "replace_linear_with_monarch",
]
