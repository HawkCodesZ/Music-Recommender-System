"""
Music Recommendation System
A deep learning-based content-based music recommendation system.
"""

__version__ = "1.0.0"
__author__ = "Sagnik Gangopadhyay"

from src.audio_processor import AudioProcessor
from src.data_collector import SpotifyDataCollector
from src.vae_model import VAEModel
from src.recommender import MusicRecommender

__all__ = [
    'AudioProcessor',
    'SpotifyDataCollector',
    'VAEModel',
    'MusicRecommender',
]
