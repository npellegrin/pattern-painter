"""pattern-painter: turn a photo into a paint-by-numbers pattern."""

from pattern_painter.cli import main
from pattern_painter.pipeline import Pattern, photo_to_pattern

__all__ = ["Pattern", "main", "photo_to_pattern"]
