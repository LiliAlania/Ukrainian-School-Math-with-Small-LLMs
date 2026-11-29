from pathlib import Path
import pandas as pd


def load_splits(directory):
    """Read existing EDA split; never silently create a new one."""
    directory = Path(directory)
    train, val, manifest = [pd.read_csv(directory / name, dtype=str, keep_default_na=False)
                            for name in ('train_split.csv', 'validation_split.csv', 'split_manifest.csv')]
    for frame in (train, val):
        required = {'id', 'skill', 'statement', 'answer'}
        if not required <= set(frame.columns):
            raise ValueError(f'Missing columns: {required - set(frame.columns)}')
        if frame.id.duplicated().any() or (frame.id == '').any():
            raise ValueError('Invalid split IDs')
    if set(train.id) & set(val.id):
        raise ValueError('Overlapping split IDs')
    if len(train) != 1220 or len(val) != 306 or train.skill.nunique() != 29 or set(train.skill) != set(val.skill):
        raise ValueError('Unexpected split sizes or skill coverage')
    if not {'id', 'split'} <= set(manifest.columns) or manifest.id.duplicated().any():
        raise ValueError('Invalid manifest')
    labels = manifest.split.str.lower().replace({'val': 'validation', 'valid': 'validation'})
    if set(manifest.loc[labels == 'train', 'id']) != set(train.id) or set(manifest.loc[labels == 'validation', 'id']) != set(val.id) or len(manifest) != len(train) + len(val):
        raise ValueError('Split does not match manifest')
    return train, val
