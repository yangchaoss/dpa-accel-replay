"""Replay helpers that can be extended by independent PR source trees."""

from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

from .dpa_ops import register_deepmd_ops

__all__ = ["register_deepmd_ops"]
