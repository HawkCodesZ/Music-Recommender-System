"""
Visualization Utilities
Functions for visualizing audio features, latent space, and recommendations.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_spectrogram(
    spectrogram: np.ndarray,
    title: str = "Spectrogram",
    save_path: Optional[str] = None
):
    """
    Plot a spectrogram.
    
    Args:
        spectrogram: Spectrogram array
        title: Plot title
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(12, 4))
    plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Frequency')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_reconstruction_comparison(
    original: np.ndarray,
    reconstructed: np.ndarray,
    title: str = "Reconstruction Comparison",
    save_path: Optional[str] = None
):
    """
    Plot original and reconstructed spectrograms side by side.
    
    Args:
        original: Original spectrogram
        reconstructed: Reconstructed spectrogram
        title: Plot title
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Original
    im1 = axes[0].imshow(original.squeeze(), aspect='auto', origin='lower', cmap='viridis')
    axes[0].set_title('Original')
    axes[0].set_xlabel('Time')
    axes[0].set_ylabel('Frequency')
    plt.colorbar(im1, ax=axes[0])
    
    # Reconstructed
    im2 = axes[1].imshow(reconstructed.squeeze(), aspect='auto', origin='lower', cmap='viridis')
    axes[1].set_title('Reconstructed')
    axes[1].set_xlabel('Time')
    axes[1].set_ylabel('Frequency')
    plt.colorbar(im2, ax=axes[1])
    
    # Difference
    diff = np.abs(original.squeeze() - reconstructed.squeeze())
    im3 = axes[2].imshow(diff, aspect='auto', origin='lower', cmap='Reds')
    axes[2].set_title('Absolute Difference')
    axes[2].set_xlabel('Time')
    axes[2].set_ylabel('Frequency')
    plt.colorbar(im3, ax=axes[2])
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_training_history(
    history,
    save_path: Optional[str] = None
):
    """
    Plot training history.
    
    Args:
        history: Keras training history object
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # MAE
    if 'mae' in history.history:
        axes[1].plot(history.history['mae'], label='Training MAE')
    if 'val_mae' in history.history:
        axes[1].plot(history.history['val_mae'], label='Validation MAE')
    axes[1].set_title('Model MAE')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_latent_space_2d(
    latent_vectors: np.ndarray,
    labels: Optional[np.ndarray] = None,
    method: str = 'tsne',
    title: str = "Latent Space Visualization",
    save_path: Optional[str] = None,
    **kwargs
):
    """
    Plot 2D projection of latent space.
    
    Args:
        latent_vectors: Latent space vectors
        labels: Optional labels for coloring points
        method: Dimensionality reduction method ('tsne' or 'umap')
        title: Plot title
        save_path: Optional path to save the plot
        **kwargs: Additional arguments for the reduction method
    """
    # Reduce dimensionality
    if method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, **kwargs)
    elif method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=2, **kwargs)
        except ImportError:
            print("UMAP not installed. Using t-SNE instead.")
            reducer = TSNE(n_components=2, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"Reducing dimensionality with {method.upper()}...")
    reduced = reducer.fit_transform(latent_vectors)
    
    # Plot
    plt.figure(figsize=(12, 10))
    
    if labels is not None:
        scatter = plt.scatter(
            reduced[:, 0],
            reduced[:, 1],
            c=labels,
            cmap='tab20',
            alpha=0.6,
            s=10
        )
        plt.colorbar(scatter)
    else:
        plt.scatter(
            reduced[:, 0],
            reduced[:, 1],
            alpha=0.6,
            s=10
        )
    
    plt.title(title)
    plt.xlabel(f'{method.upper()} Component 1')
    plt.ylabel(f'{method.upper()} Component 2')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()
    
    return reduced


def plot_latent_space_interactive(
    latent_vectors: np.ndarray,
    metadata: pd.DataFrame,
    method: str = 'umap',
    color_by: Optional[str] = None,
    hover_data: Optional[List[str]] = None,
    title: str = "Interactive Latent Space",
    save_path: Optional[str] = None
):
    """
    Create interactive 2D plot of latent space using Plotly.
    
    Args:
        latent_vectors: Latent space vectors
        metadata: DataFrame with track metadata
        method: Dimensionality reduction method
        color_by: Column name to color points by
        hover_data: List of column names to show on hover
        title: Plot title
        save_path: Optional path to save the HTML
    """
    # Reduce dimensionality
    if method == 'tsne':
        from sklearn.manifold import TSNE
        reducer = TSNE(n_components=2, random_state=42)
    elif method == 'umap':
        try:
            import umap
            reducer = umap.UMAP(n_components=2, random_state=42)
        except ImportError:
            print("UMAP not installed. Using t-SNE instead.")
            reducer = TSNE(n_components=2, random_state=42)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    print(f"Reducing dimensionality with {method.upper()}...")
    reduced = reducer.fit_transform(latent_vectors)
    
    # Add reduced dimensions to metadata
    plot_df = metadata.copy()
    plot_df['x'] = reduced[:, 0]
    plot_df['y'] = reduced[:, 1]
    
    # Create interactive plot
    fig = px.scatter(
        plot_df,
        x='x',
        y='y',
        color=color_by,
        hover_data=hover_data,
        title=title,
        labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2'},
        template='plotly_white'
    )
    
    fig.update_traces(marker=dict(size=5, opacity=0.6))
    fig.update_layout(
        width=1000,
        height=800,
        hovermode='closest'
    )
    
    if save_path:
        fig.write_html(save_path)
    
    fig.show()


def plot_similarity_heatmap(
    similarity_matrix: np.ndarray,
    track_names: Optional[List[str]] = None,
    title: str = "Track Similarity Heatmap",
    save_path: Optional[str] = None
):
    """
    Plot similarity heatmap.
    
    Args:
        similarity_matrix: Square similarity matrix
        track_names: Optional track names for labels
        title: Plot title
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(12, 10))
    
    sns.heatmap(
        similarity_matrix,
        cmap='YlOrRd',
        square=True,
        xticklabels=track_names if track_names else False,
        yticklabels=track_names if track_names else False,
        cbar_kws={'label': 'Similarity'}
    )
    
    plt.title(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_recommendations(
    query_track: pd.Series,
    recommendations: pd.DataFrame,
    title: str = "Recommendations",
    save_path: Optional[str] = None
):
    """
    Visualize recommendations for a query track.
    
    Args:
        query_track: Series with query track info
        recommendations: DataFrame with recommended tracks
        title: Plot title
        save_path: Optional path to save the plot
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot recommendations
    y_pos = np.arange(len(recommendations))
    
    bars = ax.barh(
        y_pos,
        recommendations['similarity_score'],
        color='skyblue',
        edgecolor='navy',
        alpha=0.7
    )
    
    # Add labels
    track_labels = [
        f"{row['track_name']}\n{row['artist_name']}"
        for _, row in recommendations.iterrows()
    ]
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(track_labels)
    ax.invert_yaxis()
    ax.set_xlabel('Similarity Score')
    ax.set_title(
        f"{title}\nQuery: {query_track['track_name']} - {query_track['artist_name']}"
    )
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_genre_distribution(
    df: pd.DataFrame,
    top_n: int = 20,
    title: str = "Genre Distribution",
    save_path: Optional[str] = None
):
    """
    Plot distribution of genres in dataset.
    
    Args:
        df: DataFrame with genre information
        top_n: Number of top genres to show
        title: Plot title
        save_path: Optional path to save the plot
    """
    # Flatten genre lists
    all_genres = []
    for genres in df['artist_genres'].dropna():
        if isinstance(genres, list):
            all_genres.extend(genres)
    
    # Count genres
    genre_counts = pd.Series(all_genres).value_counts().head(top_n)
    
    # Plot
    plt.figure(figsize=(12, 8))
    genre_counts.plot(kind='barh', color='coral', edgecolor='darkred')
    plt.xlabel('Number of Tracks')
    plt.ylabel('Genre')
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def plot_feature_distributions(
    features_df: pd.DataFrame,
    features: List[str],
    save_path: Optional[str] = None
):
    """
    Plot distributions of audio features.
    
    Args:
        features_df: DataFrame with audio features
        features: List of feature names to plot
        save_path: Optional path to save the plot
    """
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feature in enumerate(features):
        if feature in features_df.columns:
            axes[idx].hist(
                features_df[feature].dropna(),
                bins=50,
                color='steelblue',
                edgecolor='black',
                alpha=0.7
            )
            axes[idx].set_title(feature)
            axes[idx].set_xlabel('Value')
            axes[idx].set_ylabel('Frequency')
            axes[idx].grid(alpha=0.3)
    
    # Hide empty subplots
    for idx in range(len(features), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    plt.show()


def main():
    """Example usage of visualization functions."""
    # Generate dummy data
    latent_vectors = np.random.randn(1000, 128)
    labels = np.random.randint(0, 10, 1000)
    
    # Plot latent space
    plot_latent_space_2d(
        latent_vectors,
        labels=labels,
        method='tsne',
        title="Example Latent Space"
    )


if __name__ == "__main__":
    main()
