import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from mdpcf.sample import encode_raw_features_for_black_box
from scripts import heldout_lof_eval as heldout


def test_offline_reference_matches_training_columns(tmp_path, monkeypatch):
    folder = tmp_path / 'data' / 'sample'
    folder.mkdir(parents=True)
    meta = {'task_type': 'binclass', 'cat_col_idx': [0, 1], 'num_col_idx': [],
            'idx_name_mapping': {'0': 'letter', '1': 'code'},
            'column_domain': {'letter': ['z', 'a'], 'code': ['2', '10', '1']}}
    (folder / 'info.json').write_text(json.dumps(meta), encoding='utf-8')
    raw = pd.DataFrame({'letter': ['z', 'a', 'z'] * 20, 'code': ['2', '10', '1'] * 20})
    training = OneHotEncoder(sparse_output=False).fit_transform(raw)
    decode = OrdinalEncoder().fit(raw).inverse_transform
    labels = np.arange(len(raw)) % 2

    def preprocess(path, *, task_type, num_encoding, inverse=False, cat_encoding=None):
        assert task_type == 'binclass' and num_encoding == 'minmax'
        if inverse:
            assert cat_encoding is None
            return None, None, None, None, None, decode, (labels, None)
        assert cat_encoding == 'one-hot'
        return (training, None), None, None, None, (labels, None)

    monkeypatch.setattr(heldout, 'REPO_ROOT', tmp_path)
    monkeypatch.setattr(heldout, 'preprocess', preprocess)
    info, _, _ = heldout.split_lofs('sample')
    assert info['column_domain'] == meta['column_domain']
    assert not np.array_equal(encode_raw_features_for_black_box(raw, meta), training)
    np.testing.assert_array_equal(encode_raw_features_for_black_box(raw, info), training)
