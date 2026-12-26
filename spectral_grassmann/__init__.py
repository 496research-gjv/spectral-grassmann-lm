"""
SpectralGrassmannLM: Spectrally Regularized Subspace Operators and Rotor Windows for Sequence Modeling.
"""
from .rotors import SkewSymmetricGenerator, build_cumulative_rotors, vech_iso
from .projectors import (
    tikhonov_push_through,
    tikhonov_ambient_projector,
    associative_affine_scan,
)
from .layers import (
    SpectralGrassmannLayer,
    ChongGrassmannLayer,
    TransformerDecoderLayer,
)
from .model import (
    SpectralGrassmannLM,
    ChongGrassmannLM,
    TransformerLM,
)

__version__ = "0.1.0"
__all__ = [
    "SkewSymmetricGenerator",
    "build_cumulative_rotors",
    "vech_iso",
    "tikhonov_push_through",
    "tikhonov_ambient_projector",
    "associative_affine_scan",
    "SpectralGrassmannLayer",
    "ChongGrassmannLayer",
    "TransformerDecoderLayer",
    "SpectralGrassmannLM",
    "ChongGrassmannLM",
    "TransformerLM",
]
