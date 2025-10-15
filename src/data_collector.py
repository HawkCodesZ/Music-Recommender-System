"""
Spotify Data Collector Module
Handles data collection from Spotify API.
"""

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials
import pandas as pd
import requests
import os
import json
from typing import List, Dict, Optional
from tqdm import tqdm
import time


class SpotifyDataCollector:
    """
    Collects music data and audio previews from Spotify API.
    """
    
    def __init__(self, credentials_path: str = "config/spotify_credentials.json"):
        """
        Initialize the Spotify Data Collector.
        
        Args:
            credentials_path: Path to JSON file with Spotify API credentials
        """
        self.credentials = self._load_credentials(credentials_path)
        self.client_id = self.credentials.get('client_id')
        self.client_secret = self.credentials.get('client_secret')
        
        # Initialize Spotify client
        credentials_manager = SpotifyClientCredentials(
            client_id=self.client_id,
            client_secret=self.client_secret
        )
        self.sp = spotipy.Spotify(client_credentials_manager=credentials_manager)
        
    def _load_credentials(self, credentials_path: str) -> Dict:
        """Load Spotify API credentials from file."""
        try:
            with open(credentials_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Credentials file not found at {credentials_path}")
            print("Creating template file...")
            template = {
                "client_id": "YOUR_CLIENT_ID_HERE",
                "client_secret": "YOUR_CLIENT_SECRET_HERE"
            }
            os.makedirs(os.path.dirname(credentials_path), exist_ok=True)
            with open(credentials_path, 'w') as f:
                json.dump(template, f, indent=4)
            raise ValueError(
                "Please add your Spotify API credentials to "
                f"{credentials_path} and try again."
            )
    
    def search_tracks(
        self,
        query: str,
        limit: int = 50,
        offset: int = 0
    ) -> List[Dict]:
        """
        Search for tracks on Spotify.
        
        Args:
            query: Search query
            limit: Number of results to return (max 50)
            offset: Offset for pagination
            
        Returns:
            List of track dictionaries
        """
        try:
            results = self.sp.search(
                q=query,
                type='track',
                limit=limit,
                offset=offset
            )
            return results['tracks']['items']
        except Exception as e:
            print(f"Error searching tracks: {str(e)}")
            return []
    
    def get_artist_top_tracks(
        self,
        artist_id: str,
        country: str = 'US'
    ) -> List[Dict]:
        """
        Get an artist's top tracks.
        
        Args:
            artist_id: Spotify artist ID
            country: Country code
            
        Returns:
            List of track dictionaries
        """
        try:
            results = self.sp.artist_top_tracks(artist_id, country=country)
            return results['tracks']
        except Exception as e:
            print(f"Error getting artist tracks: {str(e)}")
            return []
    
    def get_playlist_tracks(
        self,
        playlist_id: str,
        limit: int = 100
    ) -> List[Dict]:
        """
        Get tracks from a playlist.
        
        Args:
            playlist_id: Spotify playlist ID
            limit: Maximum number of tracks to retrieve
            
        Returns:
            List of track dictionaries
        """
        tracks = []
        offset = 0
        
        try:
            while True:
                results = self.sp.playlist_tracks(
                    playlist_id,
                    limit=min(limit - offset, 100),
                    offset=offset
                )
                
                if not results['items']:
                    break
                    
                tracks.extend([item['track'] for item in results['items']])
                offset += len(results['items'])
                
                if offset >= limit or not results['next']:
                    break
                    
            return tracks
        except Exception as e:
            print(f"Error getting playlist tracks: {str(e)}")
            return []
    
    def extract_track_info(self, track: Dict) -> Dict:
        """
        Extract relevant information from a track object.
        
        Args:
            track: Spotify track dictionary
            
        Returns:
            Dictionary with extracted track information
        """
        if not track:
            return {}
            
        return {
            'track_id': track.get('id'),
            'track_name': track.get('name'),
            'artist_id': track['artists'][0]['id'] if track.get('artists') else None,
            'artist_name': track['artists'][0]['name'] if track.get('artists') else None,
            'album_name': track['album']['name'] if track.get('album') else None,
            'album_id': track['album']['id'] if track.get('album') else None,
            'release_date': track['album']['release_date'] if track.get('album') else None,
            'duration_ms': track.get('duration_ms'),
            'popularity': track.get('popularity'),
            'preview_url': track.get('preview_url'),
            'track_uri': track.get('uri'),
            'explicit': track.get('explicit')
        }
    
    def get_audio_features(self, track_ids: List[str]) -> List[Dict]:
        """
        Get audio features for multiple tracks.
        
        Args:
            track_ids: List of Spotify track IDs
            
        Returns:
            List of audio feature dictionaries
        """
        features = []
        
        # Spotify API allows max 100 tracks per request
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i:i+100]
            try:
                batch_features = self.sp.audio_features(batch)
                features.extend([f for f in batch_features if f is not None])
            except Exception as e:
                print(f"Error getting audio features: {str(e)}")
                
        return features
    
    def get_artist_genres(self, artist_ids: List[str]) -> Dict[str, List[str]]:
        """
        Get genres for multiple artists.
        
        Args:
            artist_ids: List of Spotify artist IDs
            
        Returns:
            Dictionary mapping artist IDs to genre lists
        """
        genres_map = {}
        
        # Spotify API allows max 50 artists per request
        for i in range(0, len(artist_ids), 50):
            batch = artist_ids[i:i+50]
            try:
                artists = self.sp.artists(batch)
                for artist in artists['artists']:
                    if artist:
                        genres_map[artist['id']] = artist.get('genres', [])
            except Exception as e:
                print(f"Error getting artist genres: {str(e)}")
                
        return genres_map
    
    def download_preview(
        self,
        preview_url: str,
        track_id: str,
        output_dir: str = "data/audio_previews"
    ) -> Optional[str]:
        """
        Download audio preview from URL.
        
        Args:
            preview_url: URL to audio preview
            track_id: Spotify track ID
            output_dir: Directory to save preview
            
        Returns:
            Path to downloaded file or None if failed
        """
        if not preview_url:
            return None
            
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"{track_id}.mp3")
        
        try:
            response = requests.get(preview_url, timeout=10)
            response.raise_for_status()
            
            with open(output_path, 'wb') as f:
                f.write(response.content)
                
            return output_path
        except Exception as e:
            print(f"Error downloading preview for {track_id}: {str(e)}")
            return None
    
    def collect_dataset(
        self,
        genres: List[str],
        tracks_per_genre: int = 100,
        output_csv: str = "data/tracks_dataset.csv"
    ) -> pd.DataFrame:
        """
        Collect a dataset of tracks from multiple genres.
        
        Args:
            genres: List of genre names to search
            tracks_per_genre: Number of tracks to collect per genre
            output_csv: Path to save the dataset CSV
            
        Returns:
            DataFrame with collected track information
        """
        all_tracks = []
        
        print(f"Collecting tracks from {len(genres)} genres...")
        
        for genre in tqdm(genres, desc="Genres"):
            genre_tracks = []
            offset = 0
            
            while len(genre_tracks) < tracks_per_genre:
                # Search for tracks in this genre
                search_query = f"genre:{genre}"
                results = self.search_tracks(
                    search_query,
                    limit=50,
                    offset=offset
                )
                
                if not results:
                    break
                
                for track in results:
                    track_info = self.extract_track_info(track)
                    track_info['search_genre'] = genre
                    genre_tracks.append(track_info)
                    
                    if len(genre_tracks) >= tracks_per_genre:
                        break
                
                offset += 50
                time.sleep(0.1)  # Rate limiting
                
            all_tracks.extend(genre_tracks[:tracks_per_genre])
        
        # Create DataFrame
        df = pd.DataFrame(all_tracks)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['track_id']).reset_index(drop=True)
        
        # Get audio features for all tracks
        print("\nFetching audio features...")
        track_ids = df['track_id'].dropna().tolist()
        audio_features = self.get_audio_features(track_ids)
        
        # Merge audio features
        if audio_features:
            features_df = pd.DataFrame(audio_features)
            df = df.merge(features_df, left_on='track_id', right_on='id', how='left')
        
        # Get artist genres
        print("\nFetching artist genres...")
        artist_ids = df['artist_id'].dropna().unique().tolist()
        genres_map = self.get_artist_genres(artist_ids)
        df['artist_genres'] = df['artist_id'].map(genres_map)
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_csv), exist_ok=True)
        df.to_csv(output_csv, index=False)
        print(f"\nDataset saved to {output_csv}")
        print(f"Total tracks: {len(df)}")
        print(f"Tracks with preview URLs: {df['preview_url'].notna().sum()}")
        
        return df
    
    def download_all_previews(
        self,
        df: pd.DataFrame,
        output_dir: str = "data/audio_previews"
    ) -> pd.DataFrame:
        """
        Download all audio previews from a dataset.
        
        Args:
            df: DataFrame with track information
            output_dir: Directory to save previews
            
        Returns:
            Updated DataFrame with local file paths
        """
        df = df.copy()
        df['local_path'] = None
        
        # Filter tracks with preview URLs
        tracks_with_preview = df[df['preview_url'].notna()]
        
        print(f"Downloading {len(tracks_with_preview)} audio previews...")
        
        for idx, row in tqdm(tracks_with_preview.iterrows(), total=len(tracks_with_preview)):
            local_path = self.download_preview(
                row['preview_url'],
                row['track_id'],
                output_dir
            )
            
            if local_path:
                df.at[idx, 'local_path'] = local_path
                
            time.sleep(0.05)  # Rate limiting
        
        print(f"\nSuccessfully downloaded: {df['local_path'].notna().sum()} previews")
        
        return df


def main():
    """Example usage of SpotifyDataCollector."""
    collector = SpotifyDataCollector()
    
    # Define genres to collect
    genres = [
        'pop', 'rock', 'hip-hop', 'jazz', 'classical',
        'electronic', 'country', 'r-n-b', 'metal', 'indie'
    ]
    
    # Collect dataset
    df = collector.collect_dataset(
        genres=genres,
        tracks_per_genre=50,
        output_csv="data/tracks_dataset.csv"
    )
    
    # Download previews
    df = collector.download_all_previews(df)
    
    # Save updated dataset
    df.to_csv("data/tracks_dataset_with_paths.csv", index=False)
    
    print("\nData collection complete!")


if __name__ == "__main__":
    main()
