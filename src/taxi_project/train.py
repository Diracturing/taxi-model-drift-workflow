"""Run the initial validation search and register its verified winner."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import time
import traceback
import uuid
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, root_mean_squared_error

from taxi_project.data import (
    ROOT,
    SEED,
    TEST_MONTH,
    TRAIN_MONTHS,
    VALIDATION_MONTH,
    file_identity,
    load_month,
)
from taxi_project.features import make_features, make_pipeline
from taxi_project.search import candidate_pipeline, candidates

EXPERIMENT = "taxi-duration"
MODEL_NAME = "taxi"
SELECTION_METRIC = "validation_in_range_mae"


def configure_tracking():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:8766")
    mlflow.set_tracking_uri(uri)
    return uri


def error_metrics(target, predictions, prefix):
    target = np.asarray(target, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    if not len(target) or target.shape != predictions.shape:
        raise ValueError("Empty or mismatched evaluation arrays")
    if not np.isfinite(target).all() or not np.isfinite(predictions).all():
        raise ValueError("Nonfinite targets or predictions")
    return {
        f"{prefix}_mae": float(mean_absolute_error(target, predictions)),
        f"{prefix}_median_abs_error": float(median_absolute_error(target, predictions)),
        f"{prefix}_rmse": float(root_mean_squared_error(target, predictions)),
        f"{prefix}_bias": float(np.mean(predictions - target)),
        f"{prefix}_rows": len(target),
    }


def evaluation_metrics(target, predictions, prefix):
    target = np.asarray(target, dtype=float)
    in_range = (target >= 1) & (target <= 180)
    return {
        **error_metrics(target, predictions, f"{prefix}_all"),
        **error_metrics(target[in_range], np.asarray(predictions)[in_range], f"{prefix}_in_range"),
    }


def run_search(resume_parent=None):
    tracking_uri = configure_tracking()
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient()
    frames = [load_month(month) for month in TRAIN_MONTHS]
    training = pd.concat(frames, ignore_index=True)
    training = training.loc[training["duration_min"].between(1, 180)].reset_index(drop=True)
    validation = load_month(VALIDATION_MONTH)
    training_features = make_features(training)
    validation_features = make_features(validation)
    training_target = training["duration_min"].to_numpy(dtype=float)
    validation_target = validation["duration_min"].to_numpy(dtype=float)
    identities = {month: file_identity(month) for month in [*TRAIN_MONTHS, VALIDATION_MONTH]}
    data_version = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    configurations = candidates()
    tags = {
        "run_role": "search", "search_id": uuid.uuid4().hex,
        "training_window": "2019-01/2019-03", "validation_window": VALIDATION_MONTH,
        "data_version": data_version, "study": "retrospective",
    }
    if resume_parent:
        previous = client.get_run(resume_parent)
        if previous.info.experiment_id != experiment.experiment_id:
            raise ValueError("Resume run belongs to another experiment")
        if previous.data.tags.get("data_version") != data_version:
            raise ValueError("Cannot resume with different training/validation files")
        tags = previous.data.tags.copy()
    parent_context = (
        mlflow.start_run(run_id=resume_parent) if resume_parent
        else mlflow.start_run(run_name="initial-search", tags=tags)
    )
    with parent_context as parent:
        parent_id = parent.info.run_id
        print(f"Search parent: {parent_id} | {tracking_uri}", flush=True)
        mlflow.log_params({
            "candidate_count": len(configurations), "seed": SEED,
            "selection_metric": SELECTION_METRIC,
            "training_duration_filter": "1 <= duration_min <= 180",
        })
        mlflow.log_metrics({"training_rows": len(training), "validation_rows": len(validation)})
        mlflow.log_dict(identities, "data/identities.json")
        mlflow.log_dict(configurations, "search/configurations.json")
        mlflow.log_dict({
            "training_months": TRAIN_MONTHS, "validation_month": VALIDATION_MONTH,
            "training_rows": len(training), "validation_rows": len(validation),
            "validation_in_range_rows": int(validation["duration_min"].between(1, 180).sum()),
            "selection_metric": SELECTION_METRIC,
        }, "search/populations.json")
        mlflow.log_input(mlflow.data.from_pandas(training, targets="duration_min", name="training"),
                         context="training")
        mlflow.log_input(mlflow.data.from_pandas(validation, targets="duration_min", name="validation"),
                         context="validation")
        existing = client.search_runs(
            [experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
            max_results=1000,
        )
        completed = {
            run.data.tags["candidate_id"]: run
            for run in existing
            if run.info.status == "FINISHED" and "candidate_id" in run.data.tags
        }
        if not any(run.data.tags.get("run_role") == "baseline" and run.info.status == "FINISHED"
                   for run in existing):
            with mlflow.start_run(run_name="median-baseline", nested=True,
                                  tags={**tags, "run_role": "baseline"}):
                baseline = make_pipeline(DummyRegressor(strategy="median"))
                baseline.fit(training_features, training_target)
                mlflow.log_metrics(evaluation_metrics(
                    validation_target, baseline.predict(validation_features), "validation"
                ))
        successful = []
        for index, candidate in enumerate(configurations, start=1):
            candidate_id = candidate["candidate_id"]
            if candidate_id in completed:
                successful.append((candidate, completed[candidate_id]))
                print(f"[{index:03d}/100] Reuse {candidate_id}", flush=True)
                continue
            try:
                child_tags = {
                    **tags, "run_role": "candidate", "candidate_id": candidate_id,
                    "model_family": candidate["family"],
                }
                with mlflow.start_run(run_name=candidate_id, nested=True, tags=child_tags) as run:
                    pipeline = candidate_pipeline(candidate)
                    mlflow.log_params(pipeline.named_steps["model"].get_params())
                    started = time.perf_counter()
                    with warnings.catch_warnings(record=True) as captured:
                        warnings.simplefilter("always")
                        pipeline.fit(training_features, training_target)
                    fit_seconds = time.perf_counter() - started
                    predicted_at = time.perf_counter()
                    validation_predictions = pipeline.predict(validation_features)
                    validation_predict_seconds = time.perf_counter() - predicted_at
                    metrics = {
                        **error_metrics(training_target, pipeline.predict(training_features),
                                        "train_in_range"),
                        **evaluation_metrics(validation_target, validation_predictions, "validation"),
                        "fit_seconds": fit_seconds,
                        "validation_predict_seconds": validation_predict_seconds,
                        "warning_count": len(captured),
                    }
                    mlflow.log_metrics(metrics)
                    if captured:
                        mlflow.log_dict({"warnings": [
                            {"category": item.category.__name__, "message": str(item.message)}
                            for item in captured
                        ]}, "diagnostics/warnings.json")
                    run_id = run.info.run_id
                successful.append((candidate, client.get_run(run_id)))
                print(f"[{index:03d}/100] {candidate_id}: validation in-range MAE "
                      f"{metrics[SELECTION_METRIC]:.4f}; fit {fit_seconds:.1f}s; "
                      f"warnings {len(captured)}", flush=True)
                del pipeline
            except (
                ValueError,
                TypeError,
                RuntimeError,
                MemoryError,
                FloatingPointError,
                mlflow.MlflowException,
            ):
                print(f"[{index:03d}/100] FAILED {candidate_id}\n{traceback.format_exc()}", flush=True)
        mlflow.log_metric("successful_candidates", len(successful))
        if len(successful) != len(configurations):
            raise RuntimeError(f"Only {len(successful)}/100 candidates finished. "
                               f"Fix failures and resume with --resume {parent_id}")
        winner, winning_run = min(
            successful, key=lambda item: (item[1].data.metrics[SELECTION_METRIC],
                                          item[0]["candidate_id"])
        )
        mlflow.log_params({"winner_candidate": winner["candidate_id"],
                           "winner_run_id": winning_run.info.run_id})
        print(f"Locked validation winner: {winner['candidate_id']}. Loading test now.", flush=True)
        best_pipeline = candidate_pipeline(winner)
        refit_started = time.perf_counter()
        best_pipeline.fit(training_features, training_target)
        mlflow.log_metric("winner_refit_seconds", time.perf_counter() - refit_started)
        validation_predictions = best_pipeline.predict(validation_features)
        verified_mae = evaluation_metrics(
            validation_target, validation_predictions, "validation"
        )[SELECTION_METRIC]
        if not np.isclose(verified_mae, winning_run.data.metrics[SELECTION_METRIC], atol=1e-6):
            raise AssertionError("Winner refit did not reproduce its validation metric")
        test = load_month(TEST_MONTH)
        test_features = make_features(test)
        test_predictions = best_pipeline.predict(test_features)
        winner_metrics = {
            **evaluation_metrics(validation_target, validation_predictions, "validation"),
            **evaluation_metrics(test["duration_min"].to_numpy(), test_predictions, "test"),
        }
        mlflow.log_metrics(winner_metrics)
        mlflow.log_dict(file_identity(TEST_MONTH), "data/test_identity.json")
        mlflow.log_input(mlflow.data.from_pandas(test, targets="duration_min", name="test"),
                         context="test")
        requirements = [f"{name}=={importlib.metadata.version(name)}" for name in
                        ["scikit-learn", "pandas", "numpy", "scipy", "skops", "cloudpickle"]]
        with mlflow.start_run(run_id=winning_run.info.run_id, nested=True):
            model_info = mlflow.sklearn.log_model(
                best_pipeline, name="pipeline", serialization_format="skops",
                skops_trusted_types=["taxi_project.features.ZoneFallback", "sklearn.tree._tree.Tree"],
                code_paths=[str(ROOT / "src" / "taxi_project")], pip_requirements=requirements,
                signature=mlflow.models.infer_signature(
                    training_features.iloc[:10], best_pipeline.predict(training_features.iloc[:10])
                ), input_example=training_features.iloc[:5],
                metadata={"selection_metric": SELECTION_METRIC, "parent_search_run": parent_id},
            )
            mlflow.log_metrics({key: value for key, value in winner_metrics.items()
                                if key.startswith("test_")})
        reloaded = mlflow.sklearn.load_model(model_info.model_uri)
        if not np.allclose(reloaded.predict(test_features.iloc[:1000]), test_predictions[:1000],
                           rtol=1e-10, atol=1e-10):
            raise AssertionError("Logged pipeline reload changed predictions")
        version = mlflow.register_model(model_info.model_uri, MODEL_NAME)
        client.set_model_version_tag(MODEL_NAME, version.version, "search_id", tags["search_id"])
        client.set_model_version_tag(MODEL_NAME, version.version, "parent_run_id", parent_id)
        client.set_registered_model_alias(MODEL_NAME, "champion", version.version)
        resolved = client.get_model_version_by_alias(MODEL_NAME, "champion")
        if resolved.version != version.version:
            raise AssertionError("Champion alias resolution failed")
        mlflow.log_params({"registered_model": MODEL_NAME, "champion_version": version.version,
                           "champion_uri": f"models:/{MODEL_NAME}/{version.version}"})
        mlflow.set_tag("review_status", "awaiting_user_review")
        print(f"Champion: models:/{MODEL_NAME}@champion (version {version.version})", flush=True)
        print(f"Test in-range MAE: {winner_metrics['test_in_range_mae']:.4f}", flush=True)
        return parent_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", help="Resume a parent search after a failed/interrupted run")
    args = parser.parse_args()
    run_search(args.resume)


if __name__ == "__main__":
    main()