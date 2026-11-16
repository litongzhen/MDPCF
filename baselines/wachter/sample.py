import torch
import argparse
import warnings
import time
import joblib
import torch.nn.functional as F

from tqdm import tqdm
from contextlib import redirect_stdout
import io
import sys

from utils_train import preprocess, TabularDataset, get_name_form_args, get_black_box_model_path, save_run_config

from mdpcf.csvae.model import BBMLPCLF
from mdpcf.latent_utils import get_input_generate, recover_data, split_num_cat_target
from mdpcf.sample import (
    attach_categorical_value_orders,
    encode_raw_features_for_black_box,
    select_source_indices,
)
import numpy as np
import pandas as pd
import os
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")
from raiutils.exceptions import UserConfigValidationException
from baselines.carla_compat import TrainTestCsvCatalog, fit_encoding_map
from baselines.carla_postprocess import project_encoded_categories
from carla.data.catalog import CsvCatalog, OnlineCatalog
from carla import MLModelCatalog

from carla import MLModel
from carla.recourse_methods import Wachter
import yaml


class ProbabilityModel(torch.nn.Module):
    def __init__(self, model, encoding_map, encoding_bias, bb_min, bb_max):
        super().__init__()
        self.model = model
        self.encoding_map = encoding_map
        self.encoding_bias = encoding_bias
        self.bb_min = bb_min
        self.bb_max = bb_max

    def forward(self, x):
        z = torch.clamp(
            x @ self.encoding_map + self.encoding_bias, self.bb_min, self.bb_max
        )
        return torch.softmax(self.model(z), dim=1)


# Custom black-box models need to inherit from
# the MLModel interface
class MyOwnModel(MLModel):
    def __init__(
        self,
        data,
        data_dir,
        info,
        input_shape=66,
        device="cpu",
        encoding_method="OneHot",
        hidden_dims=None,
        model_filename=None,
    ):
        super().__init__(data)
        # The constructor can be used to load or build an
        # arbitrary black-box-model

        if encoding_method == "OneHot":
            loaded_black_box_clf = BBMLPCLF(input_shape).to(device)
            if model_filename is None:
                model_filename = f"{data_dir}/black_box_mlp.pkl"
                if hidden_dims is not None:
                    model_filename = f"{data_dir}/black_box_mlp_hidden_{hidden_dims}.pkl"
        else:
            input_shape = 64
            loaded_black_box_clf = BBMLPCLF(input_shape).to(device)
            model_filename = f"{data_dir}/black_box_mlp_ohe_drop_bin.pkl"

        self.input_shape = input_shape

        loaded_black_box_clf.load_state_dict(torch.load(model_filename, map_location=device))

        self._mymodel = loaded_black_box_clf
        self._mymodel.eval()
        self.info = info
        self.device = device

        input_cols = list(data.df.columns)
        input_cols.remove(info["target_col"])
        self.input_cols = input_cols

        # CARLA's catalog one-hot order can differ from the black-box training
        # encoding (observed on Default/GMC/Lending).  Learn the exact linear map
        # from catalog features to black-box features on the test split, so the
        # recourse search optimizes against the classifier used by evaluation.
        bb_encoded = preprocess(
            data_dir,
            task_type=info["task_type"],
            cat_encoding="one-hot",
            num_encoding="minmax",
        )[0]
        encoded_bb = bb_encoded[1]
        encoding_map, encoding_bias = fit_encoding_map(
            data, data_dir, info, input_cols
        )
        self.encoding_map = torch.tensor(
            encoding_map,
            dtype=torch.float32,
            device=device,
        )
        self.encoding_bias = torch.tensor(
            encoding_bias,
            dtype=torch.float32,
            device=device,
        )
        self.bb_min = torch.tensor(
            bb_encoded[0].min(axis=0), dtype=torch.float32, device=device
        )
        self.bb_max = torch.tensor(
            bb_encoded[0].max(axis=0), dtype=torch.float32, device=device
        )

        self._probability_model = ProbabilityModel(
            loaded_black_box_clf,
            self.encoding_map,
            self.encoding_bias,
            self.bb_min,
            self.bb_max,
        )
        self._probability_model.eval()

    # List of the feature order the ml model was trained on
    @property
    def feature_input_order(self):
        return self.input_cols

    # The ML framework the model was trained on
    @property
    def backend(self):
        return "pytorch"

    # The black-box model object
    @property
    def raw_model(self):
        return self._probability_model

    # The predict function outputs
    # the continuous prediction of the model
    def predict(self, x):
        return np.argmax(self.predict_proba(x), axis=1)

    # The predict_proba method outputs
    # the prediction as class probabilities
    def predict_proba(self, x):
        return_tensor = isinstance(x, torch.Tensor)
        if isinstance(x, pd.DataFrame):
            x = torch.tensor(x.values).float().to(self.device)
        elif not isinstance(x, torch.Tensor):
            x = torch.tensor(x).float().to(self.device)
        else:
            x = x.float().to(self.device)

        z = torch.clamp(
            x @ self.encoding_map + self.encoding_bias, self.bb_min, self.bb_max
        )
        probs = torch.softmax(self._mymodel(z), dim=1)

        if return_tensor:
            return probs
        return probs.detach().cpu().numpy()


def main(args):
    # ML_modelpath = helpers.get_adult_income_modelpath(backend="PYT")
    # # Step 2: dice_ml.Model
    # # m = dice_ml.Model(model_path=ML_modelpath, backend="PYT", func="ohe-min-max")
    # model = torch.load(ML_modelpath)

    OneHot_drop_binary = False

    if OneHot_drop_binary:
        encoding_method = "OneHot_drop_binary"
    else:
        encoding_method = "OneHot"

    dataname = args.dataname
    method = args.method
    data_dir = f"data/{dataname}"

    device = args.device
    num_samples = args.num_samples
    verbose = args.verbose
    save_path = args.save_path
    hidden_dims = args.hidden_dims

    generation_inputs = get_input_generate(args)
    info = generation_inputs["info"]
    num_inverse = generation_inputs["num_inverse"]
    cat_inverse = generation_inputs["cat_inverse"]
    y = generation_inputs["y"]
    attach_categorical_value_orders(info, cat_inverse)

    num_cols = [info["column_names"][x] for x in info["num_col_idx"]]
    cat_cols = [info["column_names"][x] for x in info["cat_col_idx"]]
    immutable = []

    output_folder_name = f"{dataname}/Wachter/"

    if num_samples > 0:
        output_folder_name = f"{output_folder_name}/{num_samples}_samples"
    else:
        output_folder_name = f"{output_folder_name}/all_samples"
    if args.total_CFs > 1:
        output_folder_name = f"{output_folder_name}_CFs_{args.total_CFs}"

    save_path = os.path.join(save_path, output_folder_name)

    if not os.path.exists(save_path):
        os.makedirs(save_path)
    save_run_config(args, save_path)

    train_set_path = f"data/{dataname}/train.csv"
    test_set_path = f"data/{dataname}/test.csv"

    dataset = TrainTestCsvCatalog(
        train_path=train_set_path,
        test_path=test_set_path,
        continuous=num_cols,
        categorical=cat_cols,
        immutables=immutable,
        target=info["target_col"],
        encoding_method=encoding_method,
    )

    test_df_encoded = dataset.df_test

    data_name = dataname

    X_num_cat_ohe, _, _, _, _ = preprocess(
        data_dir,
        task_type=info["task_type"],
        cat_encoding="one-hot",
        num_encoding="minmax",
    )

    input_shape = X_num_cat_ohe[0].shape[-1]

    model_filename = get_black_box_model_path(args, data_dir, cat_encoding="one-hot")
    model = MyOwnModel(
        dataset,
        data_dir,
        info,
        input_shape=input_shape,
        device=args.device,
        encoding_method=encoding_method,
        hidden_dims=hidden_dims,
        model_filename=model_filename,
    )

    with open("baselines/CARLA/experimental_setup.yaml", "r") as f:
        setup_catalog = yaml.safe_load(f)

    hyperparameters = setup_catalog["recourse_methods"]["wachter"]["hyperparams"]
    hyperparameters["data_name"] = data_name

    # hyperparameters["vae_params"]["layers"] = [
    #     sum(model.get_mutable_mask())
    # ] + hyperparameters["vae_params"]["layers"]

    hyperparameters["encoding_method"] = encoding_method

    hyperparameters["epochs"] = 500
    # hyperparameters["vae_params"]["batch_size"] = 1000

    target_class_index = int(args.target_class)
    target_one_hot = [0.0, 0.0]
    target_one_hot[target_class_index] = 1.0
    hyperparameters["y_target"] = target_one_hot

    print(hyperparameters)

    categories = dataset.encoder.categories_

    continuous_feature_indexes = list(range(0, len(dataset.continuous)))

    categorical_feature_indexes = []
    current_index = len(dataset.continuous)

    for category in categories:
        if len(category) == 2 and encoding_method == "OneHot_drop_binary":
            categorical_feature_indexes.append([current_index])
            current_index += 1
        else:
            categorical_feature_indexes.append(
                list(range(current_index, current_index + len(category)))
            )
            current_index += len(category)

    # print(continuous_feature_indexes)
    # print(categorical_feature_indexes)
    # print(categories)
    # exit(1)

    hyperparameters["continuous_feature_indexes"] = continuous_feature_indexes
    hyperparameters["categorical_feature_indexes"] = categorical_feature_indexes

    hyperparameters["binary_cat_features"] = True
    hyperparameters["device"] = device

    column_names = info["column_names"].copy()
    target_col = info["target_col"]
    column_names.remove(target_col)
    test_tensor_input = torch.tensor(
        X_num_cat_ohe[1], dtype=torch.float32, device=args.device
    )
    with torch.no_grad():
        test_probs = torch.softmax(model._mymodel(test_tensor_input), dim=1).cpu().numpy()
        test_preds = np.argmax(test_probs, axis=1)

    source_start = int(getattr(args, "source_start", 0))
    indices_negative_class = select_source_indices(
        test_preds,
        target_class_index=target_class_index,
        num_samples=num_samples,
        source_start=source_start,
    )
    factuals = test_df_encoded.iloc[indices_negative_class]

    # data_name = "adult"
    # dataset = OnlineCatalog(data_name, encoding_method="OneHot")

    # ml_model = MLModelCatalog(
    #     dataset,
    #     model_type="ann",
    #     # load_online=True,
    #     backend="pytorch",
    # )
    # hyperparameters = {
    #     "data_name": data_name,
    #     "vae_params": {
    #         "layers": [sum(ml_model.get_mutable_mask()), 512, 256, 8],
    #     },
    # }

    # print(dataset.df.shape)

    # hyperparameters = {
    #     "data_name": data_name,
    #     "n_search_samples": 100,
    #     "p_norm": 1,
    #     "step": 0.1,
    #     "max_iter": 1000,
    #     "clamp": True,
    #     "binary_cat_features": True,
    #     "vae_params": {
    #         "layers": [sum(ml_model.get_mutable_mask()), 64, 8],
    #         "train": True,
    #         "lambda_reg": 1e-6,
    #         "epochs": 50,
    #         "lr": 1e-3,
    #         "batch_size": 32,
    #     },
    # }
    # rv = CCHVAE(ml_model, hyperparameters)

    # exit(1)

    rv = Wachter(model, hyperparameters)

    counterfactuals_enc = rv.get_counterfactuals(factuals)

    counterfactuals_enc = counterfactuals_enc.reset_index(drop=True)

    # nan_indices = counterfactuals_enc[counterfactuals_enc.isna().any(axis=1)].index

    # not_nan_indices = counterfactuals_enc.dropna().index

    # pd.set_option('display.max_rows', None)
    # pd.set_option('display.max_columns', None)

    counterfactuals_enc_found = project_encoded_categories(counterfactuals_enc.dropna(), dataset)

    # print(counterfactuals_enc_found)

    cols = ["id"] + column_names

    if counterfactuals_enc_found.empty:
        print("No valid Wachter counterfactuals generated for current settings.")
        syn_df = pd.DataFrame(columns=cols + ["target_prob"])
    else:
        counterfactuals_found = dataset.inverse_transform(counterfactuals_enc_found)
        aligned_encoded = encode_raw_features_for_black_box(counterfactuals_found, info)
        with torch.no_grad():
            aligned_tensor = torch.tensor(
                aligned_encoded, dtype=torch.float32, device=args.device
            )
            target_probs_final = torch.softmax(
                model._mymodel(aligned_tensor), dim=1
            )[:, target_class_index].cpu().numpy()
        counterfactuals_found["target_prob"] = target_probs_final
        counterfactuals_found["id"] = list(counterfactuals_enc_found.index)
        syn_df = counterfactuals_found[cols + ["target_prob"]]

    syn_df.to_csv(os.path.join(save_path, "cfs.csv"), index=False)

    test_df = pd.read_csv(test_set_path)

    negative_test_df = test_df.iloc[indices_negative_class].reset_index(drop=True)

    negative_test_df["id"] = list(range(len(negative_test_df)))

    negative_test_df = negative_test_df[cols]

    negative_test_df.to_csv(
        os.path.join(save_path, "original_test_samples.csv"), index=False
    )

    print("Saving sampled data to {}".format(save_path))


if __name__ == "__main__":
    from utils import get_args, prepare_runtime_args

    args = prepare_runtime_args(get_args())
    main(args)
