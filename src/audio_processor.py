"""
Audio Processing Module
Handles audio feature extraction including mel spectrograms, MFCCs, and chromagrams.
"""

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from typing import Tuple, Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class AudioProcessor:
    """
    Processes audio files and extracts various audio features.
    """
    
    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 2048,
        hop_length: int = 512,
        n_mels: int = 128,
        n_mfcc: int = 20,
        duration: Optional[float] = 30.0
    ):
        """
        Initialize the AudioProcessor.
        
        Args:
            sample_rate: Target sampling rate for audio
            n_fft: Length of FFT window
            hop_length: Number of samples between successive frames
            n_mels: Number of mel bands
            n_mfcc: Number of MFCCs to extract
            duration: Duration to process (None for full audio)
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.duration = duration
        
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load an audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (audio signal, sample rate)
        """
        try:
            audio, sr = librosa.load(
                audio_path,
                sr=self.sample_rate,
                duration=self.duration
            )
            return audio, sr
        except Exception as e:
            raise ValueError(f"Error loading audio file {audio_path}: {str(e)}")
    
    def extract_mel_spectrogram(
        self,
        audio: np.ndarray,
        return_db: bool = True
    ) -> np.ndarray:
        """
        Extract mel spectrogram from audio signal.
        
        Args:
            audio: Audio signal
            return_db: Whether to return in decibel scale
            
        Returns:
            Mel spectrogram array
        """
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        
        if return_db:
            mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
        return mel_spec
    
    def extract_mfcc(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract Mel-frequency cepstral coefficients.
        
        Args:
            audio: Audio signal
            
        Returns:
            MFCC array
        """
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        return mfcc
    
    def extract_chromagram(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract chromagram (pitch class distribution).
        
        Args:
            audio: Audio signal
            
        Returns:
            Chromagram array
        """
        chroma = librosa.feature.chroma_stft(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        return chroma
    
    def extract_all_features(
        self,
        audio_path: str
    ) -> Dict[str, np.ndarray]:
        """
        Extract all audio features from a file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary containing all extracted features
        """
        audio, sr = self.load_audio(audio_path)
        
        features = {
            'mel_spectrogram': self.extract_mel_spectrogram(audio),
            'mfcc': self.extract_mfcc(audio),
            'chromagram': self.extract_chromagram(audio),
            'audio': audio,
            'sample_rate': sr
        }
        
        return features
    
    def normalize_feature(
        self,
        feature: np.ndarray,
        method: str = 'minmax'
    ) -> np.ndarray:
        """
        Normalize feature array.
        
        Args:
            feature: Feature array to normalize
            method: Normalization method ('minmax' or 'standard')
            
        Returns:
            Normalized feature array
        """
        if method == 'minmax':
            min_val = np.min(feature)
            max_val = np.max(feature)
            normalized = (feature - min_val) / (max_val - min_val + 1e-8)
        elif method == 'standard':
            mean = np.mean(feature)
            std = np.std(feature)
            normalized = (feature - mean) / (std + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
            
        return normalized
    
    def resize_feature(
        self,
        feature: np.ndarray,
        target_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Resize feature to target shape.
        
        Args:
            feature: Feature array
            target_shape: Target (height, width)
            
        Returns:
            Resized feature array
        """
        # Convert to PIL Image for resizing
        if feature.ndim == 2:
            # Normalize to 0-255 range
            feature_norm = self.normalize_feature(feature, method='minmax')
            feature_uint8 = (feature_norm * 255).astype(np.uint8)
            
            img = Image.fromarray(feature_uint8)
            img_resized = img.resize((target_shape[1], target_shape[0]), Image.LANCZOS)
            
            # Convert back to normalized float
            result = np.array(img_resized).astype(np.float32) / 255.0
            return result
        else:
            raise ValueError("Feature must be 2D for resizing")
    
    def create_composite_image(
        self,
        audio_path: str,
        output_path: Optional[str] = None,
        target_size: Tuple[int, int] = (128, 512)
    ) -> np.ndarray:
        """
        Create a composite image with all audio features stacked.
        
        Args:
            audio_path: Path to audio file
            output_path: Optional path to save the image
            target_size: Target size for each feature
            
        Returns:
            Composite image array (3 channels: mel, mfcc, chroma)
        """
        features = self.extract_all_features(audio_path)
        
        # Resize and normalize each feature
        mel_resized = self.resize_feature(
            features['mel_spectrogram'],
            target_size
        )
        
        mfcc_resized = self.resize_feature(
            features['mfcc'],
            target_size
        )
        
        chroma_resized = self.resize_feature(
            features['chromagram'],
            target_size
        )
        
        # Stack as RGB channels
        composite = np.stack([mel_resized, mfcc_resized, chroma_resized], axis=-1)
        
        if output_path:
            self.save_composite_image(composite, output_path)
            
        return composite
    
    def save_composite_image(
        self,
        composite: np.ndarray,
        output_path: str
    ):
        """
        Save composite image to disk.
        
        Args:
            composite: Composite image array
            output_path: Path to save the image
        """
        # Convert to 0-255 range
        composite_uint8 = (composite * 255).astype(np.uint8)
        
        # Save using PIL
        img = Image.fromarray(composite_uint8, mode='RGB')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        img.save(output_path)
    
    def visualize_features(
        self,
        audio_path: str,
        save_path: Optional[str] = None
    ):
        """
        Visualize all extracted features.
        
        Args:
            audio_path: Path to audio file
            save_path: Optional path to save the visualization
        """
        features = self.extract_all_features(audio_path)
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # Plot mel spectrogram
        librosa.display.specshow(
            features['mel_spectrogram'],
            sr=self.sample_rate,
            hop_length=self.hop_length,
            x_axis='time',
            y_axis='mel',
            ax=axes[0],
            cmap='viridis'
        )
        axes[0].set_title('Mel Spectrogram')
        axes[0].set_ylabel('Mel Frequency')
        
        # Plot MFCC
        librosa.display.specshow(
            features['mfcc'],
            sr=self.sample_rate,
            hop_length=self.hop_length,
            x_axis='time',
            ax=axes[1],
            cmap='viridis'
        )
        axes[1].set_title('MFCC')
        axes[1].set_ylabel('MFCC Coefficients')
        
        # Plot chromagram
        librosa.display.specshow(
            features['chromagram'],
            sr=self.sample_rate,
            hop_length=self.hop_length,
            x_axis='time',
            y_axis='chroma',
            ax=axes[2],
            cmap='viridis'
        )
        axes[2].set_title('Chromagram')
        axes[2].set_ylabel('Pitch Class')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()


def main():
    """Example usage of AudioProcessor."""
    processor = AudioProcessor()
    
    # Example: Process a single audio file
    audio_path = "path/to/audio.mp3"
    
    # Extract all features
    features = processor.extract_all_features(audio_path)
    print(f"Mel Spectrogram shape: {features['mel_spectrogram'].shape}")
    print(f"MFCC shape: {features['mfcc'].shape}")
    print(f"Chromagram shape: {features['chromagram'].shape}")
    
    # Create composite image
    composite = processor.create_composite_image(
        audio_path,
        output_path="output/composite.png"
    )
    print(f"Composite image shape: {composite.shape}")


if __name__ == "__main__":
    main()
