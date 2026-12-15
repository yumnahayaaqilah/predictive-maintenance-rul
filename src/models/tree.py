"""LightGBM model for RUL regression."""
from lightgbm import LGBMRegressor


def make_lgbm(params: dict, seed: int) -> LGBMRegressor:
    """Return a LightGBM regressor that gives the same result on every run."""
    return LGBMRegressor(
        **params,
        subsample_freq=1,  # without this, LightGBM ignores `subsample`
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )