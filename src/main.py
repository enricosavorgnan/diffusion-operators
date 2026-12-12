import argparse
import numpy as np
import sklearn as sk
import yaml

from src.data import *
from src.models import *
from src.systems import *
from src.train import *
from src.compare import *
from src.verify import *
from src.vis import *


def main(config):
    # Set seed
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    # Define parameters
    mode = config["mode"]
    device = config["device"]
    verify = config["verification"]["do"]
    plot = config["plot"]["do"]
    save = config["save"]["do"]

    # Todo: Define system
    system_name = config["system"]["name"]
    system_params = config["system"]["params"]
    system = eval(system_name)(system_params)

    # Todo: Define model
    model_name = config["model"]["name"]
    model_params = config["model"]["params"]
    model = eval(model_name)(model_params).to(device)

    # Todo: Compute data trajectories
    data_train, data_val, data_test = get_data(system=system)

    # Training / Evaluation / Comparison Pipeline
    if mode == "load":
        # Todo: Load checkpoints
        pass
    if mode == "train":
        # Todo: Create train pipeline
       pass
    elif mode == "eval":
        # Todo: Create eval pipeline
        pass
    elif mode == "compare":
        # Todo: Create compare pipeline
        # for comparing many models
        pass

    # Verification / Uncertainty Quantification Pipeline
    if verify is True:
        # Todo: Create verification pipeline
        pass

    # Plotting pipeline
    if plot is True:
        # Todo: Create plots
        pass

    # Save results
    if save is True:
        # Todo: Save
        pass

    return



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PDE-Refiner implementation")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    config = {
        "mode": "train",            # train | load | eval | compare
        "seed": 42,                 # Random seed for reproducibility
        "device": "xpu",            # cuda | xpu | cpu
        "data": {

        },
        "system": {
            "name": "SomeName",
            "params": {

            }
        },
        "model": {
            "name": "SomeModelName",
            "refine": False
        },
        "verification": {
            "do": True,             # True | False
            "name": "SomeVerifyName"
        },
        "plot": {
            "do": True,             # True | False
            "plots": [1, 2, 3]
        },
        "load": {
            "path": "results/",
        },
        "save": {
            "do": True,             # True | False
            "path": "results/",
            "checkpoint": "model.pt"
        }

    }
    if args.config is not None:
        config = yaml.safe_load(open(args.config, "r"))

    main(config=config)


