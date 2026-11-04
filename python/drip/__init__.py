"""drip: Fast, modular, physically-based hydrology playground in Rust with Python bindings."""

from ._drip import Model, ModelConfig, schema
from .ai import calibrate
from . import ai

__version__ = "0.1.0"
__all__ = ["Model", "ModelConfig", "schema", "calibrate", "ai"]
