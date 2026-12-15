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