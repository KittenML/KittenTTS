"""The optional MLX backend for Kitten-ASR.

Selected with `KittenASR(..., backend="mlx")`. Nothing here is imported unless
that backend is chosen, so `mlx` stays an optional dependency, and this path
needs neither torch nor the transformers model classes.
"""

from .backend import MLXBackend, validate_environment

__all__ = ["MLXBackend", "validate_environment"]
