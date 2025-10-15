"""
Utility functions for data preprocessing and manipulation.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple, List, Optional
import os


def split_train_test(
    data: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split data into train and test sets.
    
    Args:
        data: Data array to split
        test_size: Proportion of data for testing
        random_state: Random seed
        
    Returns:
        Tuple of (train_data, test_data)
    """
    train_data, test_data = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state
    )
    
    return train_data, test_data


def normalize_array(
    array: np.ndarray,
    method: str = 'minmax'
) -> np.ndarray:
    """
    Normalize an array.
    
    Args:
        array: Input array
        method: Normalization method ('minmax' or 'standard')
        
    Returns:
        Normalized array
    """
    if method == 'minmax':
        min_val = np.min(array)
        max_val = np.max(array)
        normalized = (array - min_val) / (max_val - min_val + 1e-8)
    elif method == 'standard':
        mean = np.mean(array)
        std = np.std(array)
        normalized = (array - mean) / (std + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def pad_or_truncate(
    array: np.ndarray,
    target_length: int,
    axis: int = -1
) -> np.ndarray:
    """
    Pad or truncate array to target length along specified axis.
    
    Args:
        array: Input array
        target_length: Target length
        axis: Axis to pad/truncate along
        
    Returns:
        Padded or truncated array
    """
    current_length = array.shape[axis]
    
    if current_length > target_length:
        # Truncate
        indices = [slice(None)] * array.ndim
        indices[axis] = slice(0, target_length)
        return array[tuple(indices)]
    elif current_length < target_length:
        # Pad
        pad_width = [(0, 0)] * array.ndim
        pad_width[axis] = (0, target_length - current_length)
        return np.pad(array, pad_width, mode='constant')
    else:
        return array


def batch_generator(
    data: np.ndarray,
    batch_size: int,
    shuffle: bool = True
):
    """
    Generate batches of data.
    
    Args:
        data: Input data array
        batch_size: Size of each batch
        shuffle: Whether to shuffle data
        
    Yields:
        Batches of data
    """
    n_samples = len(data)
    indices = np.arange(n_samples)
    
    if shuffle:
        np.random.shuffle(indices)
    
    for start_idx in range(0, n_samples, batch_size):
        end_idx = min(start_idx + batch_size, n_samples)
        batch_indices = indices[start_idx:end_idx]
        yield data[batch_indices]


def load_and_combine_csvs(
    file_paths: List[str],
    drop_duplicates: bool = True,
    duplicate_subset: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Load and combine multiple CSV files.
    
    Args:
        file_paths: List of CSV file paths
        drop_duplicates: Whether to drop duplicate rows
        duplicate_subset: Columns to consider for duplicates
        
    Returns:
        Combined DataFrame
    """
    dfs = []
    
    for path in file_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            dfs.append(df)
        else:
            print(f"File not found: {path}")
    
    if not dfs:
        return pd.DataFrame()
    
    combined_df = pd.concat(dfs, ignore_index=True)
    
    if drop_duplicates:
        combined_df = combined_df.drop_duplicates(
            subset=duplicate_subset
        ).reset_index(drop=True)
    
    return combined_df


def save_processed_data(
    data: np.ndarray,
    save_path: str,
    metadata: Optional[dict] = None
):
    """
    Save processed data with optional metadata.
    
    Args:
        data: Data array to save
        save_path: Path to save file
        metadata: Optional metadata dictionary
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    if save_path.endswith('.npy'):
        np.save(save_path, data)
    elif save_path.endswith('.npz'):
        if metadata:
            np.savez(save_path, data=data, **metadata)
        else:
            np.savez(save_path, data=data)
    else:
        raise ValueError("Save path must end with .npy or .npz")
    
    print(f"Data saved to {save_path}")


def load_processed_data(
    load_path: str,
    return_metadata: bool = False
):
    """
    Load processed data.
    
    Args:
        load_path: Path to load from
        return_metadata: Whether to return metadata
        
    Returns:
        Data array or tuple of (data, metadata)
    """
    if load_path.endswith('.npy'):
        data = np.load(load_path)
        return data if not return_metadata else (data, {})
    elif load_path.endswith('.npz'):
        npz_file = np.load(load_path)
        data = npz_file['data']
        
        if return_metadata:
            metadata = {key: npz_file[key] for key in npz_file.files if key != 'data'}
            return data, metadata
        else:
            return data
    else:
        raise ValueError("Load path must end with .npy or .npz")


def filter_dataframe(
    df: pd.DataFrame,
    conditions: dict
) -> pd.DataFrame:
    """
    Filter DataFrame based on multiple conditions.
    
    Args:
        df: Input DataFrame
        conditions: Dictionary of column: value pairs
        
    Returns:
        Filtered DataFrame
    """
    filtered_df = df.copy()
    
    for column, value in conditions.items():
        if column in filtered_df.columns:
            if isinstance(value, (list, tuple)):
                filtered_df = filtered_df[filtered_df[column].isin(value)]
            else:
                filtered_df = filtered_df[filtered_df[column] == value]
    
    return filtered_df.reset_index(drop=True)


def create_cross_validation_splits(
    data: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create cross-validation splits.
    
    Args:
        data: Data array
        n_splits: Number of splits
        random_state: Random seed
        
    Returns:
        List of (train_indices, val_indices) tuples
    """
    from sklearn.model_selection import KFold
    
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = []
    
    for train_idx, val_idx in kf.split(data):
        splits.append((train_idx, val_idx))
    
    return splits


def get_class_weights(
    labels: np.ndarray
) -> dict:
    """
    Calculate class weights for imbalanced data.
    
    Args:
        labels: Array of class labels
        
    Returns:
        Dictionary of class weights
    """
    from sklearn.utils.class_weight import compute_class_weight
    
    classes = np.unique(labels)
    weights = compute_class_weight(
        'balanced',
        classes=classes,
        y=labels
    )
    
    return {c: w for c, w in zip(classes, weights)}


def main():
    """Example usage of preprocessing functions."""
    # Generate dummy data
    data = np.random.rand(1000, 128, 128, 1)
    
    # Split data
    train_data, test_data = split_train_test(data, test_size=0.2)
    print(f"Train shape: {train_data.shape}")
    print(f"Test shape: {test_data.shape}")
    
    # Save processed data
    save_processed_data(
        train_data,
        "data/train_data.npz",
        metadata={'description': 'Training spectrograms'}
    )


if __name__ == "__main__":
    main()
