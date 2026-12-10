"""Tabular GAN for synthetic data generation (requires the ``torch`` extra)."""
from .gan import GAN, Discriminator, Generator

__all__ = ["GAN", "Generator", "Discriminator"]
