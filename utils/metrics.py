"""
Evaluation Metrics
Functions for evaluating recommendation quality.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error


def precision_at_k(
    recommended: List,
    relevant: List,
    k: int
) -> float:
    """
    Calculate Precision@K.
    
    Args:
        recommended: List of recommended items
        relevant: List of relevant items
        k: Number of top recommendations to consider
        
    Returns:
        Precision@K score
    """
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    
    relevant_recommended = [item for item in recommended_k if item in relevant_set]
    
    return len(relevant_recommended) / k if k > 0 else 0.0


def recall_at_k(
    recommended: List,
    relevant: List,
    k: int
) -> float:
    """
    Calculate Recall@K.
    
    Args:
        recommended: List of recommended items
        relevant: List of relevant items
        k: Number of top recommendations to consider
        
    Returns:
        Recall@K score
    """
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    
    relevant_recommended = [item for item in recommended_k if item in relevant_set]
    
    return len(relevant_recommended) / len(relevant_set) if len(relevant_set) > 0 else 0.0


def mean_reciprocal_rank(
    recommended: List[List],
    relevant: List[List]
) -> float:
    """
    Calculate Mean Reciprocal Rank (MRR).
    
    Args:
        recommended: List of recommendation lists
        relevant: List of relevant items lists
        
    Returns:
        MRR score
    """
    reciprocal_ranks = []
    
    for rec_list, rel_list in zip(recommended, relevant):
        rel_set = set(rel_list)
        
        for i, item in enumerate(rec_list, 1):
            if item in rel_set:
                reciprocal_ranks.append(1.0 / i)
                break
        else:
            reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def ndcg_at_k(
    recommended: List,
    relevant: List,
    k: int
) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain @ K.
    
    Args:
        recommended: List of recommended items
        relevant: List of relevant items with relevance scores
        k: Number of top recommendations to consider
        
    Returns:
        NDCG@K score
    """
    recommended_k = recommended[:k]
    
    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(recommended_k, 1):
        if item in relevant:
            dcg += 1.0 / np.log2(i + 1)
    
    # Calculate ideal DCG
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(
    recommended: List[List],
    relevant: List[List],
    k: int
) -> float:
    """
    Calculate Hit Rate @ K.
    
    Args:
        recommended: List of recommendation lists
        relevant: List of relevant items lists
        k: Number of top recommendations to consider
        
    Returns:
        Hit Rate@K score
    """
    hits = 0
    
    for rec_list, rel_list in zip(recommended, relevant):
        rec_k = set(rec_list[:k])
        rel_set = set(rel_list)
        
        if rec_k.intersection(rel_set):
            hits += 1
    
    return hits / len(recommended) if len(recommended) > 0 else 0.0


def coverage(
    recommended: List[List],
    all_items: List
) -> float:
    """
    Calculate catalog coverage.
    
    Args:
        recommended: List of recommendation lists
        all_items: List of all possible items
        
    Returns:
        Coverage score
    """
    recommended_items = set()
    for rec_list in recommended:
        recommended_items.update(rec_list)
    
    return len(recommended_items) / len(all_items) if len(all_items) > 0 else 0.0


def diversity(
    recommended: List[List],
    similarity_matrix: np.ndarray,
    item_to_idx: Dict
) -> float:
    """
    Calculate intra-list diversity (average dissimilarity).
    
    Args:
        recommended: List of recommendation lists
        similarity_matrix: Item-item similarity matrix
        item_to_idx: Mapping from items to indices
        
    Returns:
        Average diversity score
    """
    diversities = []
    
    for rec_list in recommended:
        if len(rec_list) < 2:
            continue
        
        similarities = []
        for i, item1 in enumerate(rec_list):
            for item2 in rec_list[i+1:]:
                idx1 = item_to_idx.get(item1)
                idx2 = item_to_idx.get(item2)
                
                if idx1 is not None and idx2 is not None:
                    similarities.append(similarity_matrix[idx1, idx2])
        
        if similarities:
            # Diversity is 1 - similarity
            diversities.append(1.0 - np.mean(similarities))
    
    return np.mean(diversities) if diversities else 0.0


def novelty(
    recommended: List[List],
    item_popularity: Dict[any, float]
) -> float:
    """
    Calculate novelty (recommends less popular items).
    
    Args:
        recommended: List of recommendation lists
        item_popularity: Dictionary mapping items to popularity scores
        
    Returns:
        Average novelty score
    """
    novelties = []
    
    for rec_list in recommended:
        for item in rec_list:
            pop = item_popularity.get(item, 0)
            # Novelty is inverse of popularity
            novelties.append(-np.log2(pop + 1e-10))
    
    return np.mean(novelties) if novelties else 0.0


def serendipity(
    recommended: List[List],
    expected: List[List],
    relevant: List[List],
    k: int
) -> float:
    """
    Calculate serendipity (unexpected but relevant recommendations).
    
    Args:
        recommended: List of recommendation lists
        expected: List of expected recommendations
        relevant: List of relevant items
        k: Number of top recommendations to consider
        
    Returns:
        Serendipity score
    """
    serendipity_scores = []
    
    for rec_list, exp_list, rel_list in zip(recommended, expected, relevant):
        rec_k = set(rec_list[:k])
        exp_set = set(exp_list)
        rel_set = set(rel_list)
        
        # Serendipitous items are relevant but not expected
        serendipitous = rec_k.intersection(rel_set).difference(exp_set)
        
        serendipity_scores.append(len(serendipitous) / k if k > 0 else 0.0)
    
    return np.mean(serendipity_scores) if serendipity_scores else 0.0


def reconstruction_error(
    original: np.ndarray,
    reconstructed: np.ndarray
) -> Dict[str, float]:
    """
    Calculate reconstruction error metrics.
    
    Args:
        original: Original data
        reconstructed: Reconstructed data
        
    Returns:
        Dictionary with error metrics
    """
    mse = mean_squared_error(
        original.flatten(),
        reconstructed.flatten()
    )
    
    mae = mean_absolute_error(
        original.flatten(),
        reconstructed.flatten()
    )
    
    # Peak Signal-to-Noise Ratio
    max_val = np.max(original)
    psnr = 20 * np.log10(max_val / np.sqrt(mse)) if mse > 0 else float('inf')
    
    return {
        'mse': mse,
        'mae': mae,
        'rmse': np.sqrt(mse),
        'psnr': psnr
    }


def evaluate_recommendations(
    recommender,
    test_track_ids: List[str],
    ground_truth: Optional[Dict[str, List[str]]] = None,
    k: int = 10
) -> Dict[str, float]:
    """
    Comprehensive evaluation of recommendation system.
    
    Args:
        recommender: MusicRecommender instance
        test_track_ids: List of test track IDs
        ground_truth: Optional dictionary mapping track IDs to relevant tracks
        k: Number of recommendations to evaluate
        
    Returns:
        Dictionary with evaluation metrics
    """
    results = {
        'avg_similarity': [],
        'std_similarity': []
    }
    
    if ground_truth:
        results.update({
            'precision@k': [],
            'recall@k': [],
            'ndcg@k': []
        })
    
    for track_id in test_track_ids:
        try:
            recommendations = recommender.recommend_by_track_id(
                track_id,
                n_recommendations=k
            )
            
            # Average similarity
            results['avg_similarity'].append(
                recommendations['similarity_score'].mean()
            )
            results['std_similarity'].append(
                recommendations['similarity_score'].std()
            )
            
            if ground_truth and track_id in ground_truth:
                recommended_ids = recommendations['track_id'].tolist()
                relevant_ids = ground_truth[track_id]
                
                results['precision@k'].append(
                    precision_at_k(recommended_ids, relevant_ids, k)
                )
                results['recall@k'].append(
                    recall_at_k(recommended_ids, relevant_ids, k)
                )
                results['ndcg@k'].append(
                    ndcg_at_k(recommended_ids, relevant_ids, k)
                )
        
        except Exception as e:
            print(f"Error evaluating {track_id}: {str(e)}")
            continue
    
    # Calculate averages
    summary = {}
    for metric, values in results.items():
        if values:
            summary[f'mean_{metric}'] = np.mean(values)
            summary[f'std_{metric}'] = np.std(values)
    
    return summary


def main():
    """Example usage of evaluation metrics."""
    # Example data
    recommended = [['A', 'B', 'C', 'D', 'E']]
    relevant = [['B', 'D', 'F']]
    
    # Calculate metrics
    print(f"Precision@5: {precision_at_k(recommended[0], relevant[0], 5)}")
    print(f"Recall@5: {recall_at_k(recommended[0], relevant[0], 5)}")
    print(f"NDCG@5: {ndcg_at_k(recommended[0], relevant[0], 5)}")
    print(f"Hit Rate@5: {hit_rate_at_k(recommended, relevant, 5)}")


if __name__ == "__main__":
    main()
