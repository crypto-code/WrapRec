"""Item features for a wrapper's content scorer, independent of backbone inputs."""

from pathlib import Path

import numpy as np
import torch


MISSING_SCORER_FEATURES = (
    'needs at least one item feature table; check vision_feature_file and text_feature_file in the dataset folder'
)


def _feature_files(config):
    root, dataset = config.get('data_path'), config.get('dataset')
    if root is None or not dataset:
        return
    folder = Path(root) / dataset
    for key, setting in (('v', 'vision_feature_file'), ('t', 'text_feature_file')):
        filename = config.get(setting)
        if filename:
            path = folder / filename
            if path.is_file():
                yield key, path


def has_scorer_features(backbone, config):
    """Check for backbone features or prepared dataset files without loading the files."""
    return (any(feature is not None for feature in backbone.modal_features.values())
            or next(_feature_files(config), None) is not None)


def load_scorer_features(backbone, config):
    """Prefer effective backbone features; otherwise load features for the scorer only."""
    features = backbone.modal_features
    if any(feature is not None for feature in features.values()):
        return features

    features = {'v': None, 't': None}
    for key, path in _feature_files(config):
        table = np.load(path, allow_pickle=False)
        if table.ndim != 2 or table.shape[0] != backbone.n_items or table.shape[1] == 0:
            raise ValueError(f'{path}: expected shape [{backbone.n_items}, D] with D > 0, got {table.shape}')
        features[key] = torch.as_tensor(table, dtype=torch.float32, device=backbone.device)
    if all(feature is None for feature in features.values()):
        raise ValueError(f'The content scorer {MISSING_SCORER_FEATURES}')
    return features
