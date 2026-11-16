import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import preprocessing
from sklearn.preprocessing import OneHotEncoder


def load_carla_source():
    repo_root = Path(__file__).resolve().parents[1]
    carla_root = repo_root / "baselines" / "CARLA"
    dice_root = repo_root / "baselines" / "dice" / "DiCE-official"
    if not carla_root.exists():
        raise FileNotFoundError(f"Local CARLA source tree not found: {carla_root}")
    if not dice_root.exists():
        raise FileNotFoundError(f"Local DiCE source tree not found: {dice_root}")

    for source_root in [dice_root, carla_root]:
        source_root_str = str(source_root)
        if source_root_str in sys.path:
            sys.path.remove(source_root_str)
        sys.path.insert(0, str(source_root))

    sys.modules.setdefault("tensorflow.contrib", types.ModuleType("tensorflow.contrib"))
    sys.modules.setdefault(
        "tensorflow.contrib.eager", types.ModuleType("tensorflow.contrib.eager")
    )
    if not hasattr(np, "float"):
        np.float = float
    if not hasattr(OneHotEncoder, "get_feature_names"):
        OneHotEncoder.get_feature_names = OneHotEncoder.get_feature_names_out
    original_one_hot_encoder = preprocessing.OneHotEncoder

    def compatible_one_hot_encoder(*args, **kwargs):
        if "sparse" in kwargs and "sparse_output" not in kwargs:
            kwargs["sparse_output"] = kwargs.pop("sparse")
        encoder = original_one_hot_encoder(*args, **kwargs)
        if not hasattr(encoder, "get_feature_names"):
            encoder.get_feature_names = encoder.get_feature_names_out
        return encoder

    preprocessing.OneHotEncoder = compatible_one_hot_encoder

    return carla_root


CARLA_ROOT = load_carla_source()

from carla.data.catalog.catalog import DataCatalog  # noqa: E402


def fit_encoding_map(catalog, data_dir, info, input_cols):
    """Return a stable linear map from CARLA features to black-box features.

    Numeric features get a per-column scale; categorical one-hot columns are
    matched exactly (a permutation).  Unlike a dense least-squares map, this
    matrix is well-conditioned, so gradients through the recourse search do not
    explode on off-manifold candidates.
    """
    import numpy as _np

    from utils_train import preprocess as _preprocess

    carla_features = catalog.df_test[input_cols].to_numpy(dtype=_np.float64)
    black_box_features = _preprocess(
        data_dir,
        task_type=info["task_type"],
        cat_encoding="one-hot",
        num_encoding="minmax",
    )[0][1]
    n_numeric = len(info["num_col_idx"])
    mapping = _np.zeros(
        (carla_features.shape[1], black_box_features.shape[1]), dtype=_np.float32
    )
    bias = _np.zeros(black_box_features.shape[1], dtype=_np.float32)
    for index in range(n_numeric):
        column = carla_features[:, index]
        target = black_box_features[:, index]
        design = _np.stack(
            [column, _np.ones_like(column)], axis=1
        )
        coefficients, *_ = _np.linalg.lstsq(design, target, rcond=None)
        mapping[index, index] = coefficients[0]
        bias[index] = coefficients[1]
    for target_index in range(n_numeric, black_box_features.shape[1]):
        target = black_box_features[:, target_index]
        best_diff = _np.inf
        best_index = None
        for index in range(n_numeric, carla_features.shape[1]):
            diff = float(_np.abs(carla_features[:, index] - target).max())
            if diff < best_diff:
                best_diff = diff
                best_index = index
        if best_index is not None and best_diff < 1e-6:
            mapping[best_index, target_index] = 1.0
    return mapping, bias


class TrainTestCsvCatalog(DataCatalog):
    def __init__(
        self,
        train_path,
        test_path,
        continuous,
        categorical,
        immutables,
        target,
        scaling_method="MinMax",
        encoding_method="OneHot_drop_binary",
    ):
        self._continuous = continuous
        self._categorical = categorical
        self._immutables = immutables
        self._target = target

        train_raw = pd.read_csv(train_path)
        test_raw = pd.read_csv(test_path)
        raw = pd.concat([train_raw, test_raw], ignore_index=True)

        super().__init__(
            "custom", raw, train_raw, test_raw, scaling_method, encoding_method
        )

        # Keep CARLA's full-data MinMax so the autoencoder-based baselines receive
        # features in [0, 1] (their VAE reconstruction uses BCE).  The mismatch
        # with the black box's train-only scaling is corrected by the stable
        # affine/permutation map in ``fit_encoding_map``.

        self._df = self.transform(raw)
        self._df_train = self.transform(train_raw)
        self._df_test = self.transform(test_raw)

        # Reorder columns to the black box's feature order: continuous features in
        # ``info['num_col_idx']`` order, then categorical one-hot blocks in
        # ``info['cat_col_idx']`` order.  The raw CSV column order is not
        # guaranteed to match, and CARLA otherwise feeds the classifier permuted
        # numeric columns (observed on Default/GMC/Lending).
        encoded_features = list(self.encoder.get_feature_names(self.categorical))
        ordered_columns = (
            list(self.continuous)
            + [self.target]
            + encoded_features
            + [
                column
                for column in self._df.columns
                if column not in set(self.continuous) | {self.target} | set(encoded_features)
            ]
        )
        self._df = self._df[ordered_columns]
        self._df_train = self._df_train[ordered_columns]
        self._df_test = self._df_test[ordered_columns]

    @property
    def continuous(self):
        return self._continuous

    @property
    def categorical(self):
        return self._categorical

    @property
    def immutables(self):
        return self._immutables

    @property
    def target(self):
        return self._target
