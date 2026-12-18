"""Pickup-time features and training-fitted categorical zone handling."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["hour", "weekday", "PULocationID", "DOLocationID"]
ZONE_COLUMNS = ["PULocationID", "DOLocationID"]


def make_features(frame):
    pickup = pd.to_datetime(frame["tpep_pickup_datetime"])
    if pickup.isna().any():
        raise ValueError("Missing pickup timestamps require an explicit inference policy")
    return pd.DataFrame(
        {
            "hour": pickup.dt.hour,
            "weekday": pickup.dt.day_of_week,
            "PULocationID": frame["PULocationID"],
            "DOLocationID": frame["DOLocationID"],
        },
        index=frame.index,
    )


class ZoneFallback(TransformerMixin, BaseEstimator):
    def fit(self, inputs, target=None):
        self.known_zones_ = {
            column: set(inputs[column].dropna()) for column in ZONE_COLUMNS
        }
        return self

    def transform(self, inputs):
        result = inputs.copy()
        for column in ZONE_COLUMNS:
            result[column] = result[column].where(
                result[column].notna() & result[column].isin(self.known_zones_[column]), 264
            )
        return result


def make_pipeline(estimator, linear=False):
    time_transform = StandardScaler() if linear else "passthrough"
    encoding = ColumnTransformer(
        [
            ("time", time_transform, ["hour", "weekday"]),
            ("zones", OneHotEncoder(handle_unknown="ignore"), ZONE_COLUMNS),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [("zone_fallback", ZoneFallback()), ("encoding", encoding), ("model", estimator)]
    )