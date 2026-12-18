import warnings
import numpy as np
import pandas as pd
import tensorflow as tf


def normalize(inputs, mean, std):
    return (inputs - mean) / std


def denorm(norm_inputs, mean, std):
    if isinstance(norm_inputs, dict):
        return {name: denorm(t, mean, std) for name, t in norm_inputs.items()}
    norm_inputs = tf.cast(norm_inputs, tf.float32)
    return norm_inputs * std + mean


def load_csv_with_header_map(path, datetime_col=0):
    df = pd.read_csv(path)
    df = df.drop(df.columns[datetime_col], axis=1)
    header_map = {col: idx for idx, col in enumerate(df.columns)}
    return df.to_numpy(dtype=object), header_map


def get_cols(data, col_names, header_map, context=""):
    missing = [n for n in col_names if n not in header_map]
    if missing:
        warnings.warn(
            f"Column(s) not found in data{f' ({context})' if context else ''}: {missing}. "
            "They will be skipped."
        )
    valid   = [n for n in col_names if n in header_map]
    indices = [header_map[n] for n in valid]
    col_map = {name: idx for idx, name in enumerate(valid)}
    return data[:, indices].astype(np.float64), col_map
