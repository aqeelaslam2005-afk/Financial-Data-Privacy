
from pathlib import Path
import numpy as np
import pandas as pd
from flwr.common import NDArrays
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

FEATURES = [
    "transaction_amount",
    "transaction_hour",
    "type_online",
    "type_transfer",
    "type_pos",
]

N_FEATURES = len(FEATURES)


def prepare_features(df):
    X = pd.DataFrame(index=df.index)
    X["transaction_amount"] = df["transaction_amount"] / 5000.0
    X["transaction_hour"] = df["transaction_hour"] / 23.0
    X["type_online"] = (df["transaction_type"] == "Online").astype(int)
    X["type_transfer"] = (df["transaction_type"] == "Transfer").astype(int)
    X["type_pos"] = (df["transaction_type"] == "POS").astype(int)
    return X[FEATURES].to_numpy(dtype=np.float64)


def get_model_params(model: LogisticRegression) -> NDArrays:
    return [model.coef_, model.intercept_]


def set_model_params(model: LogisticRegression, params: NDArrays):
    model.coef_ = np.asarray(params[0])
    model.intercept_ = np.asarray(params[1])
    return model


def set_initial_params(model):
    model.classes_ = np.array([0, 1])
    model.coef_ = np.zeros((1, N_FEATURES), dtype=np.float64)
    model.intercept_ = np.zeros(1, dtype=np.float64)


def create_log_reg_and_instantiate_parameters():
    model = LogisticRegression(
        max_iter=100,
        warm_start=True,
        solver="lbfgs",
        random_state=42,
    )
    set_initial_params(model)
    return model


def load_data(partition_id: int, num_partitions: int):
    if num_partitions != 5:
        raise ValueError("This prototype expects exactly five bank clients.")

    bank_id = partition_id + 1
    project_root = Path(__file__).resolve().parents[2]

    csv_path = (
        project_root
        / "data"
        / "bank_partitions"
        / f"bank_{bank_id}.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} not found. Generate and partition synthetic data first."
        )

    df = pd.read_csv(csv_path)
    X = prepare_features(df)
    y = df["is_fraud"].astype(int).to_numpy()

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
