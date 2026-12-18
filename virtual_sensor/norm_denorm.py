import numpy as np
import pandas as pd
import tensorflow as tf
import warnings

def normalize(inputs, mean, std):
    """
    Normalises input using mean
    """
    norm = (inputs - mean) / std
    return norm

def denorm(norm_inputs, mean, std):
    """  
    Denormalises input using mean
    """
    if isinstance(norm_inputs, dict):
        return {
            name: denorm(tensor, mean, std)
            for name, tensor in norm_inputs.items()
        }
    else:
        norm_inputs = tf.cast(norm_inputs, tf.float32)
        denorm = (norm_inputs * std) + mean
        
    return denorm

def load_csv_with_header_map(path, datetime_col=0):
    df = pd.read_csv(path)
    df = df.drop(df.columns[datetime_col], axis=1)
    header_map = {col: idx for idx, col in enumerate(df.columns)}
    return df.to_numpy(dtype=object), header_map

def get_cols(data, col_names, header_map, context=""):
    missing = [name for name in col_names if name not in header_map]
    if missing:
        warnings.warn(f"Column(s) not found in data{f' ({context})' if context else ''}: {missing}")
    
    valid_names = [name for name in col_names if name in header_map]
    indices = [header_map[name] for name in valid_names]
    col_map = {name: idx for idx, name in enumerate(valid_names)}
    return data[:, indices].astype(np.float64), col_map 