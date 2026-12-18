"""Pinned-champion access and model-free drift measures for notebooks 05-08."""

import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from taxi_project.data import (
    DRIFT_MONTHS,
    SEED,
    TEST_MONTH,
    TRAIN_MONTHS,
    VALIDATION_MONTH,
    load_month,
)
from taxi_project.features import make_features
from taxi_project.train import MODEL_NAME, configure_tracking, evaluation_metrics

ALIAS = "champion"
REFERENCE = "Training"
COMPARISONS = {
    "Validation": VALIDATION_MONTH,
    "Test": TEST_MONTH,
    **{month: month for month in DRIFT_MONTHS},
}
POPULATIONS = [REFERENCE, *COMPARISONS]
FEATURES = ["hour", "weekday", "PULocationID", "DOLocationID"]
ZONES = ["PULocationID", "DOLocationID"]
PREDICTION_EDGES = np.append(np.arange(0, 61, 1.0), np.inf)


def load_populations():
    """Cleaned pooled training reference plus six unfiltered comparison populations."""
    training = pd.concat([load_month(month) for month in TRAIN_MONTHS], ignore_index=True)
    training = training.loc[training["duration_min"].between(1, 180)].reset_index(drop=True)
    frames = {REFERENCE: training}
    frames.update({name: load_month(month) for name, month in COMPARISONS.items()})
    return frames


def pin_champion():
    """Resolve models:/taxi@champion once and load that exact registered version."""
    configure_tracking()
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, ALIAS)
    pinned_uri = f"models:/{MODEL_NAME}/{version.version}"
    model = mlflow.sklearn.load_model(pinned_uri)
    return model, {"version": str(version.version), "run_id": version.run_id, "uri": pinned_uri}


def assert_champion_unchanged(pin):
    version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, ALIAS).version
    assert str(version) == pin["version"], "champion alias moved during analysis"


def predict(model, frame):
    predictions = np.asarray(model.predict(make_features(frame)), dtype=float)
    if len(predictions) != len(frame) or not np.isfinite(predictions).all():
        raise ValueError("Prediction failure: wrong length or nonfinite values")
    return predictions


def js_divergence(p, q):
    """Jensen-Shannon divergence in bits (0 identical, 1 disjoint) between histograms."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2) ** 2)


def category_counts(values, categories):
    """Counts per reference category with a final bin for missing or unseen values."""
    series = pd.Series(values)
    known = series.where(series.isin(categories))
    counts = known.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    return np.append(counts, float(known.isna().sum()))


def prediction_counts(predictions):
    # Rounding first keeps float noise from moving values across a bin boundary.
    rounded = np.round(np.asarray(predictions, dtype=float), 6)
    return np.histogram(rounded, bins=PREDICTION_EDGES)[0].astype(float)


def pair_keys(frame):
    return frame["PULocationID"].astype("Int64").astype(str) + ">" + (
        frame["DOLocationID"].astype("Int64").astype(str)
    )


def input_drift_tables(frames):
    """JS divergence, missing share and unseen share against the training reference."""
    reference = frames[REFERENCE]
    pickups = pd.to_datetime(reference["tpep_pickup_datetime"])
    categories = {
        "hour": list(range(24)), "weekday": list(range(7)),
        **{zone: sorted(reference[zone].dropna().unique()) for zone in ZONES},
    }
    observed_pairs = pair_keys(reference).unique()
    js, missing, unseen = {}, {}, {}
    ref_features = make_features(reference)
    assert (ref_features["hour"] == pickups.dt.hour).all()
    for name, frame in frames.items():
        features = make_features(frame)
        js[name], missing[name], unseen[name] = {}, {}, {}
        for feature in FEATURES:
            reference_counts = category_counts(ref_features[feature], categories[feature])
            counts = category_counts(features[feature], categories[feature])
            js[name][feature] = js_divergence(reference_counts, counts)
            absent = features[feature].isna().mean() if feature in ZONES else 0.0
            missing[name][feature] = float(absent)
            unseen[name][feature] = float(counts[-1] / len(frame) - absent)
        pairs = pair_keys(frame)
        both_present = frame[ZONES].notna().all(axis=1)
        missing[name]["PU>DO pair"] = float((~both_present).mean())
        unseen[name]["PU>DO pair"] = float((both_present & ~pairs.isin(observed_pairs)).mean())
    to_frame = lambda table: pd.DataFrame(table).T.reindex(list(frames))
    return to_frame(js), to_frame(missing), to_frame(unseen)


def sampling_floor(training, rows=150_000, seed=SEED):
    """Input JS between disjoint training subsets of the same sizes as the comparison data."""
    order = np.random.RandomState(seed).permutation(len(training))
    part = training.iloc[order[:rows]].reset_index(drop=True)
    rest = training.iloc[order[rows:]].reset_index(drop=True)
    js, _, _ = input_drift_tables({REFERENCE: rest, "Sampling floor": part})
    return js.loc["Sampling floor"]


def stage1_metrics(pin):
    """Stage 1 metrics logged on the registered champion's own training run."""
    return mlflow.MlflowClient().get_run(pin["run_id"]).data.metrics


def prediction_drift(predictions):
    """JS divergence on fixed bins and Wasserstein distance (minutes) to the reference."""
    from scipy.stats import wasserstein_distance

    reference = predictions[REFERENCE]
    reference_counts = prediction_counts(reference)
    rows = {
        name: {
            "js_divergence": js_divergence(reference_counts, prediction_counts(values)),
            "wasserstein_min": float(wasserstein_distance(reference, values)),
            "mean_prediction": float(np.mean(values)),
            "median_prediction": float(np.median(values)),
        }
        for name, values in predictions.items()
    }
    return pd.DataFrame(rows).T.reindex(list(predictions))


def one_hot(sparse=False):
    return OneHotEncoder(handle_unknown="ignore", sparse_output=sparse, dtype=np.float32)


def elbow_index(values):
    """Point farthest from the chord between the first and last scree values."""
    values = np.asarray(values, dtype=float)
    x = np.linspace(0, 1, len(values))
    y = (values - values.min()) / (values.max() - values.min())
    distance = np.abs(y - (y[0] + (y[-1] - y[0]) * x)) / np.hypot(1, y[-1] - y[0])
    return int(np.argmax(distance))


def fit_pca_reference(training, max_components=100, fit_rows=100_000, seed=SEED):
    """Encoder and PCA fitted on a training subsample; the other half is a held-out reference."""
    features = make_features(training)
    fit_part, holdout = train_test_split(
        np.arange(len(training)), test_size=0.5, random_state=seed
    )
    fit_part = np.random.RandomState(seed).permutation(fit_part)[:fit_rows]
    encoder = one_hot().fit(features.iloc[fit_part])
    pca = PCA(n_components=max_components, svd_solver="randomized", random_state=seed)
    pca.fit(encoder.transform(features.iloc[fit_part]))
    return encoder, pca, training.iloc[holdout].reset_index(drop=True)


def reconstruction_loss(encoder, pca, frame, components, chunk=50_000):
    """Per-row mean squared reconstruction error in the training-encoded space."""
    features = make_features(frame)
    losses = []
    for start in range(0, len(features), chunk):
        encoded = encoder.transform(features.iloc[start:start + chunk])
        scores = pca.transform(encoded)
        scores[:, components:] = 0
        losses.append(((encoded - pca.inverse_transform(scores)) ** 2).mean(axis=1))
    return np.concatenate(losses)


def domain_classifier(reference, comparison, rows=40_000, seed=SEED, regularization=0.1):
    """Fixed L2 logistic classifier: reference vs one comparison population."""
    size = min(rows, len(reference), len(comparison))
    sample = pd.concat(
        [reference.sample(size, random_state=seed), comparison.sample(size, random_state=seed)],
        ignore_index=True,
    )
    label = np.r_[np.zeros(size), np.ones(size)]
    fit_index, holdout_index = train_test_split(
        np.arange(len(sample)), test_size=0.3, stratify=label, random_state=seed
    )
    features = make_features(sample)
    encoder = one_hot(sparse=True).fit(features.iloc[fit_index])
    model = LogisticRegression(C=regularization, max_iter=1000, random_state=seed)
    train_x = encoder.transform(features.iloc[fit_index])
    with warnings.catch_warnings():  # C is deprecated only in newer scikit-learn
        warnings.simplefilter("ignore", FutureWarning)
        model.fit(train_x, label[fit_index])
    holdout_x = encoder.transform(features.iloc[holdout_index])
    scores = {}
    for part, x, y in [("train", train_x, label[fit_index]),
                       ("holdout", holdout_x, label[holdout_index])]:
        probability = model.predict_proba(x)[:, 1]
        scores[f"{part}_auc"] = float(roc_auc_score(y, probability))
        scores[f"{part}_log_loss"] = float(log_loss(y, probability))
    scores["rows_per_class"] = size
    scores["train_rows"], scores["holdout_rows"] = len(fit_index), len(holdout_index)
    return scores, encoder, model


def top_drivers(encoder, model, count=6):
    names = encoder.get_feature_names_out(FEATURES)
    order = np.argsort(model.coef_[0])
    pick = lambda idx: pd.DataFrame(
        {"feature": names[idx], "coefficient": model.coef_[0][idx]}
    )
    return pick(order[::-1][:count]), pick(order[:count])


def performance_table(frames, predictions):
    """MAE, median AE, RMSE and bias for all trips and for actual 1-180 minute trips."""
    rows = {}
    for name in COMPARISONS:
        target = frames[name]["duration_min"].to_numpy(dtype=float)
        metrics = evaluation_metrics(target, predictions[name], "m")
        rows[name] = {key.replace("m_", "", 1): value for key, value in metrics.items()}
    table = pd.DataFrame(rows).T
    return table.loc[:, [c for c in table.columns if c.startswith("all_")]], table.loc[
        :, [c for c in table.columns if c.startswith("in_range_")]
    ]
