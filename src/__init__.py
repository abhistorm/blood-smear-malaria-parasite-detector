"""Synthetic blood-smear malaria parasite detector (research fixture only)."""
from .renderer import STAGES, render_slide, make_dataset
from .model import MLP
__all__ = ["STAGES", "render_slide", "make_dataset", "MLP"]
