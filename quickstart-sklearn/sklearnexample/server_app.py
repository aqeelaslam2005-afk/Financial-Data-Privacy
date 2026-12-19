import joblib
from flwr.app import ArrayRecord, Context
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
from sklearnexample.task import create_log_reg_and_instantiate_parameters, get_model_params, set_model_params

app = ServerApp()

@app.main()
def main(grid: Grid, context: Context):
    rounds = context.run_config["num-server-rounds"]
    model = create_log_reg_and_instantiate_parameters(context.run_config["penalty"])
    initial_arrays = ArrayRecord(get_model_params(model))
    strategy = FedAvg(
        fraction_train=1.0,
        fraction_evaluate=1.0,
        min_available_nodes=5,
    )
    result = strategy.start(grid=grid, initial_arrays=initial_arrays, num_rounds=rounds)
    if context.run_config["save-model"]:
        set_model_params(model, result.arrays.to_numpy_ndarrays())
        joblib.dump(model, "logreg_model.pkl")
        print("Saved final model to logreg_model.pkl")
