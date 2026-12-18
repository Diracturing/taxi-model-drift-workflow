"""Bounded candidate definitions shared by initial and later searches."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import ParameterGrid

from taxi_project.data import SEED
from taxi_project.features import make_pipeline


def candidates():
    spaces = [
        ("Ridge", {"alpha": np.logspace(-3, 3, 20).tolist()}),
        ("ElasticNet", {"alpha": np.logspace(-4, 0, 10).tolist(), "l1_ratio": [0.1, 0.9]}),
        ("RandomForest", {"n_estimators": [30, 50], "max_depth": [8, 12, 16, 24, 32],
                          "min_samples_leaf": [10, 30]}),
        ("ExtraTrees", {"n_estimators": [30, 50], "max_depth": [8, 12, 16, 24, 32],
                        "min_samples_leaf": [10, 30]}),
        ("GradientBoosting", {"n_estimators": [40, 80], "max_depth": [2, 3],
                              "learning_rate": [0.03, 0.06, 0.1, 0.15, 0.2]}),
    ]
    return [
        {"candidate_id": f"{family}-{index:02d}", "family": family, "parameters": parameters}
        for family, space in spaces
        for index, parameters in enumerate(ParameterGrid(space), start=1)
    ]


def candidate_pipeline(candidate):
    family = candidate["family"]
    parameters = candidate["parameters"]
    if family == "Ridge":
        model = Ridge(solver="lsqr", tol=1e-5, **parameters)
    elif family == "ElasticNet":
        model = ElasticNet(max_iter=5000, tol=1e-3, random_state=SEED, **parameters)
    elif family == "RandomForest":
        model = RandomForestRegressor(random_state=SEED, n_jobs=2, **parameters)
    elif family == "ExtraTrees":
        model = ExtraTreesRegressor(random_state=SEED, n_jobs=2, **parameters)
    elif family == "GradientBoosting":
        model = GradientBoostingRegressor(
            random_state=SEED, subsample=0.5, max_features="sqrt",
            min_samples_leaf=30, **parameters
        )
    else:
        raise ValueError(f"Unknown family: {family}")
    return make_pipeline(model, linear=family in {"Ridge", "ElasticNet"})