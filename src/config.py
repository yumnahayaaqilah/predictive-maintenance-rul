"""Locked modeling decisions. Change a value only after updating the decision log."""
from src.data import SENSOR_COLS

RUL_CAP = 125
N_SPLITS = 5
SEED = 42

# Constant in FD001, except s6, which has two values and adds no accuracy.
DROPPED_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
FEATURE_SENSORS = [s for s in SENSOR_COLS if s not in DROPPED_SENSORS]

# Look-back lengths, in cycles, for the rolling features.
ROLLING_WINDOWS = [10, 30]

# Random search for LightGBM.
LGBM_TRIALS = 20
LGBM_SEARCH_SPACE = {
    "n_estimators": [200, 400, 800],
    "learning_rate": [0.02, 0.05, 0.1],
    "num_leaves": [7, 15, 31, 63],
    "min_child_samples": [20, 50, 100, 200],
    "colsample_bytree": [0.3, 0.6, 1.0],
    "subsample": [0.6, 0.8, 1.0],
    "reg_lambda": [0, 1, 10],
}

# Best setting from the random search in notebooks/03_models.ipynb.
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 7,
    "min_child_samples": 50,
    "colsample_bytree": 1.0,
    "subsample": 0.6,
    "reg_lambda": 1,
}

# Sequence models (1D-CNN and LSTM).
SEQUENCE_LENGTH = 50
TORCH_TRAINING = {"max_epochs": 40, "patience": 6, "batch_size": 256, "stop_units": 16}
TORCH_TRIALS = 8
CNN_SEARCH_SPACE = {
    "learning_rate": [0.0005, 0.001, 0.003],
    "channels": [(16, 32), (32, 64)],
    "dropout": [0.2, 0.5],
}
LSTM_SEARCH_SPACE = {
    "learning_rate": [0.0005, 0.001, 0.003],
    "hidden_size": [32, 64, 128],
    "dropout": [0.2, 0.5],
}

# Final model: the average of three LSTMs with the best searched setting.
LSTM_PARAMS = {"learning_rate": 0.003, "hidden_size": 128, "dropout": 0.2}
ENSEMBLE_SEEDS = [42, 43, 44]

# Prediction intervals: one half-width per group of predicted RUL.
INTERVAL_COVERAGE = 0.90
INTERVAL_EDGES = [25, 50, 75, 100]

# Best 1D-CNN setting, kept only for the comparison on the test set.
CNN_PARAMS = {"learning_rate": 0.003, "channels": (16, 32), "dropout": 0.2}

# Workshop simulation. The workshop is our own assumption, not part of the NASA data.
PERIOD_CYCLES = 5
CAPACITY = 2
HORIZON_PERIODS = 16
START_SPREAD = 200
N_ARRANGEMENTS = 20

# Values tried when tuning each maintenance policy.
FIXED_INTERVALS = list(range(60, 201, 10))
RUL_THRESHOLDS = list(range(5, 96, 5))
SAFETY_MARGINS = [0, 5, 10, 15, 20]

# Failure cost relative to maintenance, tried besides the base value in costs.yaml.
OTHER_FAILURE_RATIOS = [5, 20]

# Cost of one unused cycle of life, tried besides the base value in costs.yaml.
OTHER_WASTED_CYCLE_COSTS = [0.005, 0.02]

# API defaults. The margin is the cheapest one found at capacity 2 in notebooks/05.
SAFETY_MARGIN = 10
MODEL_VERSION = "lstm-ensemble-v1"