
import warnings

from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from sklearn.metrics import log_loss

from sklearnexample.task import (
    create_log_reg_and_instantiate_parameters,
    get_model_params,
    load_data,
    set_model_params,
)

app = ClientApp()


@app.train()
def train(msg: Message, context: Context):
    model = create_log_reg_and_instantiate_parameters()
    set_model_params(model, msg.content["arrays"].to_numpy_ndarrays())

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]

    X_train, X_test, y_train, y_test = load_data(
        partition_id, num_partitions
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_train)

    metrics = MetricRecord({
        "num-examples": len(X_train),
        "train_logloss": log_loss(y_train, probabilities, labels=[0, 1]),
        "train_accuracy": model.score(X_train, y_train),
    })

    return Message(
        content=RecordDict({
            "arrays": ArrayRecord(get_model_params(model)),
            "metrics": metrics,
        }),
        reply_to=msg,
    )


@app.evaluate()
def evaluate(msg: Message, context: Context):
    model = create_log_reg_and_instantiate_parameters()
    set_model_params(model, msg.content["arrays"].to_numpy_ndarrays())

    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]

    X_train, X_test, y_train, y_test = load_data(
        partition_id, num_partitions
    )

    probabilities = model.predict_proba(X_test)

    metrics = MetricRecord({
        "num-examples": len(X_test),
        "test_logloss": log_loss(y_test, probabilities, labels=[0, 1]),
        "accuracy": model.score(X_test, y_test),
    })

    return Message(
        content=RecordDict({"metrics": metrics}),
        reply_to=msg,
    )
