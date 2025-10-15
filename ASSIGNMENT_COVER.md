# Music Recommendation System Using Deep Learning
## A Content-Based Approach Using Variational Autoencoders

---

## Student Information

**Name**: Sagnik Gangopadhyay  
**Registration Number**: 229310415  
**Section**: AIML A  
**Course**: Recommender Systems  
**Submission Date**: October 2025  

---

## Project Overview

This project implements a content-based music recommendation system that analyzes the acoustic properties of songs to recommend similar tracks. Unlike collaborative filtering methods that rely on user behavior patterns, this system focuses purely on the audio content, making recommendations based on what songs actually sound like.

---

## Key Features

### 1. Deep Learning Architecture
- **Model**: Variational Autoencoder (VAE)
- **Latent Space**: 128 dimensions
- **Input**: Mel spectrograms (128x128 pixels)
- **Loss Function**: MSE + KL Divergence

### 2. Audio Feature Extraction
- Mel Spectrograms
- Mel-Frequency Cepstral Coefficients (MFCCs)
- Chromagrams

### 3. Recommendation Engine
- Cosine Similarity-based search
- Support for batch recommendations
- Real-time audio analysis capability

### 4. Evaluation Metrics
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)
- NDCG@K
- Coverage & Diversity metrics

---

## Technical Stack

**Languages & Frameworks**:
- Python 3.8+
- TensorFlow/Keras (Deep Learning)
- Librosa (Audio Processing)
- Scikit-learn (ML utilities)

**Key Libraries**:
- NumPy, Pandas (Data manipulation)
- Matplotlib, Seaborn, Plotly (Visualization)
- UMAP, t-SNE (Dimensionality reduction)
- Spotipy (Spotify API integration)

---

## Project Structure

```
MusicRecommenderSystem/
├── src/                    # Source code modules
│   ├── audio_processor.py  # Audio feature extraction
│   ├── data_collector.py   # Data collection from Spotify
│   ├── vae_model.py       # VAE model implementation
│   └── recommender.py     # Recommendation engine
│
├── utils/                  # Utility functions
│   ├── visualization.py   # Plotting and visualization
│   ├── metrics.py         # Evaluation metrics
│   └── preprocessing.py   # Data preprocessing
│
├── notebooks/             # Jupyter notebooks
│   └── Main_Demonstration.ipynb
│
├── config/                # Configuration files
│   ├── config.yaml
│   └── spotify_credentials.json
│
├── data/                  # Dataset storage
├── models/                # Trained models
└── tests/                 # Unit tests
```

---

## Methodology

### Phase 1: Data Collection
1. Connect to Spotify Web API
2. Collect track metadata from multiple genres
3. Download 30-second audio previews
4. Extract audio features

### Phase 2: Feature Engineering
1. Convert audio to mel spectrograms
2. Extract MFCCs and chromagrams
3. Normalize and resize features
4. Create training dataset

### Phase 3: Model Training
1. Build Variational Autoencoder architecture
2. Train encoder-decoder network
3. Learn compact latent representations
4. Validate reconstruction quality

### Phase 4: Recommendation Generation
1. Encode all songs to latent space
2. Compute similarity matrix
3. Implement k-NN search
4. Generate ranked recommendations

### Phase 5: Evaluation
1. Calculate recommendation metrics
2. Visualize latent space with UMAP
3. Analyze recommendation quality
4. Compare with baseline methods

---

## Innovation & Originality

This implementation differs from standard approaches through:

1. **VAE Architecture**: Uses variational approach instead of standard autoencoder
2. **Modular Design**: Clean OOP structure with reusable components
3. **Comprehensive Evaluation**: Multiple metrics beyond simple similarity
4. **Interactive Visualization**: Plotly-based interactive exploration
5. **Production Ready**: Configuration files, error handling, documentation

---

## Results Summary

*To be filled after running experiments*

- Dataset Size: [Number] tracks
- Training Time: [Time] minutes
- Reconstruction Error: [MSE value]
- Average Recommendation Similarity: [Score]
- Model Size: [MB]

---

## Repository

**GitHub**: https://github.com/[your-username]/MusicRecommenderSystem  
**Documentation**: See README.md and PROJECT_GUIDE.md  
**License**: MIT License  

---

## Academic Integrity Statement

I, Sagnik Gangopadhyay (Registration Number: 229310415), hereby declare that:

1. This project is my original work
2. All code has been written by me (with AI assistance for learning)
3. External libraries and resources are properly cited
4. This work has not been submitted elsewhere
5. All references and inspirations are acknowledged

---

## Acknowledgments

- **Librosa Team**: For audio processing capabilities
- **TensorFlow Team**: For deep learning framework
- **Spotify**: For providing API access to music data
- **Course Instructor**: For guidance and project requirements

---

## References

1. Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes. arXiv preprint arXiv:1312.6114.

2. McFee, B., et al. (2015). librosa: Audio and Music Signal Analysis in Python. In Proceedings of the 14th Python in Science Conference.

3. Van den Oord, A., et al. (2016). WaveNet: A Generative Model for Raw Audio. arXiv preprint arXiv:1609.03499.

4. McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv preprint arXiv:1802.03426.

5. Schedl, M., Zamani, H., Chen, C. W., Deldjoo, Y., & Elahi, M. (2018). Current Challenges and Visions in Music Recommender Systems Research. International Journal of Multimedia Information Retrieval, 7(2), 95-116.

---

**End of Cover Page**

---

*Note: This project was created for educational purposes as part of the Recommender Systems course curriculum.*
