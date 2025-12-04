"""Spam detection package."""

from .model import SpamClassifier, SimpleSpamClassifier
from .dataset import SpamDataset, load_data, build_vocab, create_data_loaders

__version__ = "0.1.0"
__all__ = [
    "SpamClassifier",
    "SimpleSpamClassifier",
    "SpamDataset",
    "load_data",
    "build_vocab",
    "create_data_loaders",
]