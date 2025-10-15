"""
Music Recommender System
Recommends similar songs based on learned audio representations.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import os
import pickle


class MusicRecommender:
    """
    Music recommendation system using learned latent representations.
    """
    
    def __init__(
        self,
        encoder_model_path: Optional[str] = None,
        latent_space_path: Optional[str] = None,
        tracks_metadata_path: Optional[str] = None,
        normalize: bool = True
    ):
        """
        Initialize the Music Recommender.
        
        Args:
            encoder_model_path: Path to trained encoder model
            latent_space_path: Path to precomputed latent vectors
            tracks_metadata_path: Path to tracks metadata CSV
            normalize: Whether to normalize latent vectors
        """
        self.encoder = None
        self.latent_vectors = None
        self.tracks_df = None
        self.scaler = StandardScaler() if normalize else None
        self.normalize = normalize
        
        if encoder_model_path:
            self.load_encoder(encoder_model_path)
        
        if latent_space_path:
            self.load_latent_space(latent_space_path)
        
        if tracks_metadata_path:
            self.load_tracks_metadata(tracks_metadata_path)
    
    def load_encoder(self, model_path: str):
        """Load the encoder model."""
        from tensorflow import keras
        try:
            self.encoder = keras.models.load_model(model_path)
            print(f"Encoder loaded from {model_path}")
        except Exception as e:
            print(f"Error loading encoder: {str(e)}")
    
    def load_latent_space(self, latent_space_path: str):
        """Load precomputed latent vectors."""
        try:
            with open(latent_space_path, 'rb') as f:
                data = pickle.load(f)
                self.latent_vectors = data['latent_vectors']
                if self.normalize and 'scaler' in data:
                    self.scaler = data['scaler']
            print(f"Latent space loaded from {latent_space_path}")
        except Exception as e:
            print(f"Error loading latent space: {str(e)}")
    
    def load_tracks_metadata(self, metadata_path: str):
        """Load tracks metadata."""
        try:
            self.tracks_df = pd.read_csv(metadata_path)
            print(f"Tracks metadata loaded: {len(self.tracks_df)} tracks")
        except Exception as e:
            print(f"Error loading tracks metadata: {str(e)}")
    
    def build_latent_space(
        self,
        spectrograms: np.ndarray,
        track_ids: List[str]
    ) -> Dict:
        """
        Build latent space from spectrograms using encoder.
        
        Args:
            spectrograms: Array of spectrograms
            track_ids: List of corresponding track IDs
            
        Returns:
            Dictionary with latent vectors and metadata
        """
        if self.encoder is None:
            raise ValueError("Encoder not loaded. Provide encoder_model_path.")
        
        print("Encoding spectrograms to latent space...")
        
        # Get latent representations
        z_mean, _, _ = self.encoder.predict(spectrograms, verbose=1)
        
        # Normalize if requested
        if self.normalize:
            z_mean = self.scaler.fit_transform(z_mean)
        
        self.latent_vectors = z_mean
        
        # Create DataFrame with track IDs
        latent_df = pd.DataFrame(
            z_mean,
            columns=[f'latent_{i}' for i in range(z_mean.shape[1])]
        )
        latent_df['track_id'] = track_ids
        
        return {
            'latent_vectors': z_mean,
            'latent_df': latent_df,
            'track_ids': track_ids,
            'scaler': self.scaler
        }
    
    def save_latent_space(
        self,
        save_path: str,
        latent_data: Optional[Dict] = None
    ):
        """
        Save latent space to disk.
        
        Args:
            save_path: Path to save the latent space
            latent_data: Optional latent data dict (uses self.latent_vectors if None)
        """
        if latent_data is None:
            if self.latent_vectors is None:
                raise ValueError("No latent space to save")
            latent_data = {
                'latent_vectors': self.latent_vectors,
                'scaler': self.scaler
            }
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'wb') as f:
            pickle.dump(latent_data, f)
        
        print(f"Latent space saved to {save_path}")
    
    def find_similar(
        self,
        query_vector: np.ndarray,
        n_recommendations: int = 10,
        metric: str = 'cosine'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Find similar tracks to a query vector.
        
        Args:
            query_vector: Query latent vector (1D or 2D array)
            n_recommendations: Number of recommendations to return
            metric: Similarity metric ('cosine' or 'euclidean')
            
        Returns:
            Tuple of (indices, similarities/distances)
        """
        if self.latent_vectors is None:
            raise ValueError("Latent space not loaded")
        
        # Ensure query is 2D
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        
        # Calculate similarities/distances
        if metric == 'cosine':
            similarities = cosine_similarity(query_vector, self.latent_vectors)[0]
            # Higher is better for cosine similarity
            top_indices = np.argsort(similarities)[::-1][:n_recommendations]
            scores = similarities[top_indices]
        elif metric == 'euclidean':
            distances = euclidean_distances(query_vector, self.latent_vectors)[0]
            # Lower is better for euclidean distance
            top_indices = np.argsort(distances)[:n_recommendations]
            scores = distances[top_indices]
        else:
            raise ValueError(f"Unknown metric: {metric}")
        
        return top_indices, scores
    
    def recommend_by_track_id(
        self,
        track_id: str,
        n_recommendations: int = 10,
        metric: str = 'cosine',
        exclude_self: bool = True
    ) -> pd.DataFrame:
        """
        Recommend similar tracks by track ID.
        
        Args:
            track_id: Track ID to find recommendations for
            n_recommendations: Number of recommendations
            metric: Similarity metric
            exclude_self: Whether to exclude the query track from results
            
        Returns:
            DataFrame with recommendations
        """
        if self.tracks_df is None:
            raise ValueError("Tracks metadata not loaded")
        
        # Find track index
        track_idx = self.tracks_df[self.tracks_df['track_id'] == track_id].index
        
        if len(track_idx) == 0:
            raise ValueError(f"Track ID {track_id} not found")
        
        track_idx = track_idx[0]
        
        # Get query vector
        query_vector = self.latent_vectors[track_idx]
        
        # Find similar tracks
        n_to_fetch = n_recommendations + 1 if exclude_self else n_recommendations
        indices, scores = self.find_similar(query_vector, n_to_fetch, metric)
        
        # Create recommendations DataFrame
        recommendations = self.tracks_df.iloc[indices].copy()
        recommendations['similarity_score'] = scores
        
        # Exclude query track if requested
        if exclude_self:
            recommendations = recommendations[recommendations['track_id'] != track_id]
            recommendations = recommendations.head(n_recommendations)
        
        return recommendations.reset_index(drop=True)
    
    def recommend_by_index(
        self,
        track_index: int,
        n_recommendations: int = 10,
        metric: str = 'cosine',
        exclude_self: bool = True
    ) -> pd.DataFrame:
        """
        Recommend similar tracks by track index.
        
        Args:
            track_index: Track index in the dataset
            n_recommendations: Number of recommendations
            metric: Similarity metric
            exclude_self: Whether to exclude the query track
            
        Returns:
            DataFrame with recommendations
        """
        if self.latent_vectors is None:
            raise ValueError("Latent space not loaded")
        
        # Get query vector
        query_vector = self.latent_vectors[track_index]
        
        # Find similar tracks
        n_to_fetch = n_recommendations + 1 if exclude_self else n_recommendations
        indices, scores = self.find_similar(query_vector, n_to_fetch, metric)
        
        # Create recommendations DataFrame
        if self.tracks_df is not None:
            recommendations = self.tracks_df.iloc[indices].copy()
            recommendations['similarity_score'] = scores
            
            # Exclude query track if requested
            if exclude_self:
                recommendations = recommendations[recommendations.index != track_index]
                recommendations = recommendations.head(n_recommendations)
        else:
            recommendations = pd.DataFrame({
                'track_index': indices,
                'similarity_score': scores
            })
        
        return recommendations.reset_index(drop=True)
    
    def recommend_by_spectrogram(
        self,
        spectrogram: np.ndarray,
        n_recommendations: int = 10,
        metric: str = 'cosine'
    ) -> pd.DataFrame:
        """
        Recommend tracks based on a new spectrogram.
        
        Args:
            spectrogram: Input spectrogram
            n_recommendations: Number of recommendations
            metric: Similarity metric
            
        Returns:
            DataFrame with recommendations
        """
        if self.encoder is None:
            raise ValueError("Encoder not loaded")
        
        # Ensure spectrogram has batch dimension
        if spectrogram.ndim == 3:
            spectrogram = np.expand_dims(spectrogram, axis=0)
        
        # Encode spectrogram
        z_mean, _, _ = self.encoder.predict(spectrogram, verbose=0)
        
        # Normalize if needed
        if self.normalize and self.scaler is not None:
            z_mean = self.scaler.transform(z_mean)
        
        # Find similar tracks
        indices, scores = self.find_similar(z_mean, n_recommendations, metric)
        
        # Create recommendations DataFrame
        if self.tracks_df is not None:
            recommendations = self.tracks_df.iloc[indices].copy()
            recommendations['similarity_score'] = scores
        else:
            recommendations = pd.DataFrame({
                'track_index': indices,
                'similarity_score': scores
            })
        
        return recommendations.reset_index(drop=True)
    
    def batch_recommend(
        self,
        track_ids: List[str],
        n_recommendations: int = 10,
        metric: str = 'cosine'
    ) -> Dict[str, pd.DataFrame]:
        """
        Get recommendations for multiple tracks.
        
        Args:
            track_ids: List of track IDs
            n_recommendations: Number of recommendations per track
            metric: Similarity metric
            
        Returns:
            Dictionary mapping track IDs to recommendation DataFrames
        """
        results = {}
        
        for track_id in track_ids:
            try:
                recommendations = self.recommend_by_track_id(
                    track_id,
                    n_recommendations,
                    metric
                )
                results[track_id] = recommendations
            except Exception as e:
                print(f"Error recommending for {track_id}: {str(e)}")
        
        return results
    
    def evaluate_recommendations(
        self,
        test_tracks: List[str],
        n_recommendations: int = 10,
        metric: str = 'cosine'
    ) -> Dict[str, float]:
        """
        Evaluate recommendation quality on test tracks.
        
        Args:
            test_tracks: List of track IDs for testing
            n_recommendations: Number of recommendations
            metric: Similarity metric
            
        Returns:
            Dictionary with evaluation metrics
        """
        # This is a placeholder for evaluation metrics
        # In a real scenario, you'd need ground truth similar tracks
        
        avg_scores = []
        
        for track_id in test_tracks:
            try:
                recommendations = self.recommend_by_track_id(
                    track_id,
                    n_recommendations,
                    metric
                )
                avg_scores.append(recommendations['similarity_score'].mean())
            except:
                continue
        
        return {
            'mean_similarity': np.mean(avg_scores),
            'std_similarity': np.std(avg_scores)
        }


def main():
    """Example usage of MusicRecommender."""
    # Initialize recommender
    recommender = MusicRecommender(
        encoder_model_path="models/encoder.h5",
        latent_space_path="data/latent_space.pkl",
        tracks_metadata_path="data/tracks_dataset.csv"
    )
    
    # Get recommendations by track ID
    track_id = "example_track_id"
    recommendations = recommender.recommend_by_track_id(
        track_id,
        n_recommendations=10
    )
    
    print(f"\nRecommendations for track {track_id}:")
    print(recommendations[['track_name', 'artist_name', 'similarity_score']])


if __name__ == "__main__":
    main()
