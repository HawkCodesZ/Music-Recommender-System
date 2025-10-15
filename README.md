# Music Recommendation System Using Deep Learning

A content-based music recommendation system that uses deep learning to analyze audio features and recommend similar songs based on their acoustic characteristics.

## Project Overview

This project implements a music recommendation system that analyzes the audio content of songs to find similar tracks. Unlike collaborative filtering approaches that rely on user behavior, this system focuses purely on the sonic properties of music, making recommendations based on what songs *sound like* rather than what users typically listen to together.

### Key Features

- **Audio Feature Extraction**: Extracts mel spectrograms, MFCCs, and chromagrams from audio files
- **Deep Learning Model**: Uses a Variational Autoencoder (VAE) to learn compact representations of audio
- **Similarity Search**: Implements cosine similarity and Euclidean distance for finding similar songs
- **Dimensionality Reduction**: Uses UMAP and t-SNE for visualizing the latent audio space
- **API Integration**: Connects to Spotify API for fetching song metadata and audio previews
- **Interactive Visualization**: Provides interactive plots to explore the music landscape

## Architecture

The system consists of several key components:

1. **Data Collection Module**: Scrapes music data from Spotify API
2. **Audio Processor**: Converts audio files to spectrograms and other representations
3. **VAE Model**: Learns compressed representations of audio features
4. **Recommendation Engine**: Finds similar songs using learned embeddings
5. **Visualization Module**: Creates interactive visualizations of the audio space

## Project Structure

```
MusicRecommenderSystem/
├── src/
│   ├── audio_processor.py      # Audio feature extraction
│   ├── data_collector.py       # Spotify API data collection
│   ├── vae_model.py            # Variational Autoencoder model
│   ├── recommender.py          # Recommendation engine
│   └── __init__.py
├── utils/
│   ├── visualization.py        # Visualization utilities
│   ├── metrics.py              # Evaluation metrics
│   └── preprocessing.py        # Data preprocessing
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_feature_extraction.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_evaluation.ipynb
│   └── 05_recommendation_demo.ipynb
├── config/
│   └── config.yaml             # Configuration settings
├── data/                       # Data directory (not tracked)
├── models/                     # Saved models (not tracked)
├── tests/                      # Unit tests
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Spotify Developer Account (for API access)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/MusicRecommenderSystem.git
cd MusicRecommenderSystem
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up Spotify API credentials:
   - Create a file `config/spotify_credentials.json`
   - Add your Spotify API credentials:
   ```json
   {
       "client_id": "your_client_id",
       "client_secret": "your_client_secret"
   }
   ```

## Usage

### 1. Data Collection

Run the data collection notebook to scrape music data:
```bash
jupyter notebook notebooks/01_data_collection.ipynb
```

### 2. Feature Extraction

Extract audio features from collected songs:
```bash
python -m src.audio_processor --input data/raw --output data/processed
```

### 3. Train the Model

Train the VAE model on extracted features:
```bash
python -m src.vae_model --config config/config.yaml --train
```

### 4. Get Recommendations

Use the recommendation engine:
```python
from src.recommender import MusicRecommender

recommender = MusicRecommender(model_path='models/vae_model.h5')
recommendations = recommender.recommend(song_name='Your Song', n_recommendations=10)
```

## Model Details

### Variational Autoencoder (VAE)

The VAE consists of:
- **Encoder**: Compresses mel spectrograms (128x128) to a 128-dimensional latent space
- **Decoder**: Reconstructs spectrograms from latent representations
- **Loss Function**: Combination of reconstruction loss (MSE) and KL divergence

### Audio Features

- **Mel Spectrogram**: Frequency representation on mel scale (perceptually relevant)
- **MFCC**: Mel-frequency cepstral coefficients (captures timbral features)
- **Chromagram**: Pitch class distribution (captures harmonic content)

## Results

The model achieves:
- Reconstruction MSE: ~0.004 on validation set
- Average cosine similarity for same-artist songs: 0.78
- Mean reciprocal rank (MRR): 0.65

## Evaluation Metrics

- **Cosine Similarity**: Measures angular distance in latent space
- **Euclidean Distance**: Measures straight-line distance in latent space
- **Mean Reciprocal Rank (MRR)**: Evaluates ranking quality
- **Precision@K**: Measures precision in top-K recommendations

## Future Enhancements

- [ ] Add collaborative filtering component for hybrid recommendations
- [ ] Implement attention mechanism in the model
- [ ] Support for longer audio samples (currently 30-second previews)
- [ ] Real-time recommendation API
- [ ] User feedback integration
- [ ] Multi-modal learning (audio + lyrics + metadata)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Spotify API for providing music data
- librosa library for audio processing
- TensorFlow/Keras for deep learning framework
- UMAP developers for dimensionality reduction

## Author

**Name**: Sagnik Gangopadhyay  
**Registration Number**: 229310415  
**Section**: AIML A  

Created as part of a Recommender Systems course project

## References

1. Kingma, D. P., & Welling, M. (2013). Auto-encoding variational bayes.
2. McFee, B., et al. (2015). librosa: Audio and music signal analysis in python.
3. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction.
4. Van den Oord, A., et al. (2016). WaveNet: A generative model for raw audio.

---

**Note**: This is an academic project for educational purposes. Please respect music copyrights when using this system.
