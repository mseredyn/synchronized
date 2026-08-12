"""Cross-process synchronization for Python instance methods."""

from ._core import Scope, configure, synchronized

__all__ = ["Scope", "configure", "synchronized"]
