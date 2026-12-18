"""Recent-data search: the same 100 candidates, fitted on February-March 2020,
selected on April 2020, refitted on February-April and tested on May 2020."""

import argparse
import hashlib
import importlib.metadata
import json
import time
import traceback
import uuid
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from taxi_project.data import ROOT, file_identity, load_month
from taxi_project.features import make_features, make_pipeline
from taxi_project.search import candidate_pipeline, candidates
from taxi_project.train import (
    EXPERIMENT,
    MODEL_NAME,
    SELECTION_METRIC,
    configure_tracking,
    error_metrics,
    evaluation_metrics,
)

SEARCH_MONTHS = ["2020-02", "2020-03"]
VALIDATION_MONTH = "2020-04"
REFIT_MONTHS = [*SEARCH_MONTHS, VALIDATION_MONTH]
TEST_MONTH = "2020-05"
PARENT_NAME = "recent-data-search"
CHALLENGER_ALIAS = "challenger"


def training_frame(months):
    frame = pd.concat([load_month(month) for month in months], ignore_index=True)
    return frame.loc[frame["duration_min"].between(1, 180)].reset_index(drop=True)


def comparison_metrics(champion, challenger, test):
    """Champion and challenger on identical May rows, with absolute and relative change."""
    features = make_features(test)
    target = test["duration_min"].to_numpy(dtype=float)
    result = {}
    for label, model in [("champion", champion), ("challenger", challenger)]:
        result.update(evaluation_metrics(target, model.predict(features), f"{label}_may"))
    for subset in ["in_range", "all"]:
        for metric in ["mae", "median_abs_error"]:
            before = result[f"champion_may_{subset}_{metric}"]
            after = result[f"challenger_may_{subset}_{metric}"]
            result[f"change_may_{subset}_{metric}"] = after - before
            result[f"pct_change_may_{subset}_{metric}"] = (after - before) / before * 100
    return result


def run_recent_search(resume_parent=None):
    tracking_uri = configure_tracking()
    experiment = mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    champion_uri = f"models:/{MODEL_NAME}/{champion.version}"
    champion_model = mlflow.sklearn.load_model(champion_uri)

    training = training_frame(SEARCH_MONTHS)
    validation = load_month(VALIDATION_MONTH)
    training_features, validation_features = make_features(training), make_features(validation)
    training_target = training["duration_min"].to_numpy(dtype=float)
    validation_target = validation["duration_min"].to_numpy(dtype=float)
    identities = {m: file_identity(m) for m in [*REFIT_MONTHS, TEST_MONTH]}
    data_version = hashlib.sha256(json.dumps(identities, sort_keys=True).encode()).hexdigest()
    configurations = candidates()
    tags = {
        "run_role": "search", "search_id": uuid.uuid4().hex,
        "training_window": "/".join([SEARCH_MONTHS[0], SEARCH_MONTHS[-1]]),
        "validation_window": VALIDATION_MONTH, "data_version": data_version,
        "study": "retrospective", "search_kind": PARENT_NAME,
        "initial_search_id": champion.tags.get("search_id", ""),
        "initial_search_run_id": champion.tags.get("parent_run_id", ""),
        "pinned_champion_version": str(champion.version), "pinned_champion_uri": champion_uri,
    }
    if resume_parent:
        previous = client.get_run(resume_parent)
        if previous.data.tags.get("data_version") != data_version:
            raise ValueError("Cannot resume with different data files")
        if "challenger_version" in previous.data.params:
            raise ValueError("This search already registered its challenger")
        tags = previous.data.tags.copy()
    parent_context = (
        mlflow.start_run(run_id=resume_parent) if resume_parent
        else mlflow.start_run(run_name=PARENT_NAME, tags=tags)
    )
    with parent_context as parent:
        parent_id = parent.info.run_id
        print(f"Recent-data parent: {parent_id} | {tracking_uri}", flush=True)
        print(f"Pinned champion: {champion_uri}", flush=True)
        mlflow.log_params({
            "candidate_count": len(configurations), "selection_metric": SELECTION_METRIC,
            "training_duration_filter": "1 <= duration_min <= 180",
            "search_months": SEARCH_MONTHS, "validation_month": VALIDATION_MONTH,
            "refit_months": REFIT_MONTHS, "test_month": TEST_MONTH,
        })
        mlflow.log_metrics({"training_rows": len(training), "validation_rows": len(validation)})
        mlflow.log_dict(identities, "data/identities.json")
        mlflow.log_dict(configurations, "search/configurations.json")
        mlflow.log_input(mlflow.data.from_pandas(training, targets="duration_min", name="training"),
                         context="training")
        mlflow.log_input(mlflow.data.from_pandas(validation, targets="duration_min",
                                                 name="validation"), context="validation")
        existing = client.search_runs(
            [experiment.experiment_id], filter_string=f"tags.mlflow.parentRunId = '{parent_id}'",
            max_results=1000,
        )
        completed = {
            run.data.tags["candidate_id"]: run for run in existing
            if run.info.status == "FINISHED" and "candidate_id" in run.data.tags
        }
        if not any(run.data.tags.get("run_role") == "baseline" and run.info.status == "FINISHED"
                   for run in existing):
            with mlflow.start_run(run_name="median-baseline", nested=True,
                                  tags={**tags, "run_role": "baseline"}):
                baseline = make_pipeline(DummyRegressor(strategy="median"))
                baseline.fit(training_features, training_target)
                mlflow.log_metrics({
                    **error_metrics(training_target, baseline.predict(training_features),
                                    "train_in_range"),
                    **evaluation_metrics(validation_target, baseline.predict(validation_features),
                                         "validation"),
                })
        successful = []
        for index, candidate in enumerate(configurations, start=1):
            candidate_id = candidate["candidate_id"]
            if candidate_id in completed:
                successful.append((candidate, completed[candidate_id]))
                print(f"[{index:03d}/100] Reuse {candidate_id}", flush=True)
                continue
            try:
                child_tags = {**tags, "run_role": "candidate", "candidate_id": candidate_id,
                              "model_family": candidate["family"]}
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
                    metrics = {
                        **error_metrics(training_target, pipeline.predict(training_features),
                                        "train_in_range"),
                        **evaluation_metrics(validation_target, validation_predictions,
                                             "validation"),
                        "fit_seconds": fit_seconds,
                        "validation_predict_seconds": time.perf_counter() - predicted_at,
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
            except (ValueError, TypeError, RuntimeError, MemoryError, FloatingPointError,
                    mlflow.MlflowException):
                print(f"[{index:03d}/100] FAILED {candidate_id}\n{traceback.format_exc()}",
                      flush=True)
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
        print(f"Locked validation winner: {winner['candidate_id']}. Refitting on "
              f"{REFIT_MONTHS[0]}/{REFIT_MONTHS[-1]}, then loading May.", flush=True)

        refit = training_frame(REFIT_MONTHS)
        refit_features, refit_target = make_features(refit), refit["duration_min"].to_numpy(float)
        test = load_month(TEST_MONTH)
        test_features = make_features(test)
        final_tags = {
            **tags, "run_role": "final_refit", "candidate_id": winner["candidate_id"],
            "model_family": winner["family"], "selected_from_run": winning_run.info.run_id,
            "training_window": f"{REFIT_MONTHS[0]}/{REFIT_MONTHS[-1]}",
            "validation_window": "none (refit)", "test_window": TEST_MONTH,
        }
        with mlflow.start_run(run_name=f"final-refit-{winner['candidate_id']}", nested=True,
                              tags=final_tags) as final_run:
            pipeline = candidate_pipeline(winner)
            mlflow.log_params(pipeline.named_steps["model"].get_params())
            started = time.perf_counter()
            pipeline.fit(refit_features, refit_target)
            mlflow.log_metric("fit_seconds", time.perf_counter() - started)
            mlflow.log_metrics(error_metrics(refit_target, pipeline.predict(refit_features),
                                             "train_in_range"))
            mlflow.log_metric("training_rows", len(refit))
            test_predictions = pipeline.predict(test_features)
            comparison = comparison_metrics(champion_model, pipeline, test)
            mlflow.log_metrics(comparison)
            mlflow.log_dict(file_identity(TEST_MONTH), "data/test_identity.json")
            mlflow.log_input(mlflow.data.from_pandas(refit, targets="duration_min",
                                                     name="refit_training"), context="training")
            mlflow.log_input(mlflow.data.from_pandas(test, targets="duration_min", name="test"),
                             context="test")
            requirements = [f"{name}=={importlib.metadata.version(name)}" for name in
                            ["scikit-learn", "pandas", "numpy", "scipy", "skops", "cloudpickle"]]
            model_info = mlflow.sklearn.log_model(
                pipeline, name="pipeline", serialization_format="skops",
                skops_trusted_types=["taxi_project.features.ZoneFallback", "sklearn.tree._tree.Tree"],
                code_paths=[str(ROOT / "src" / "taxi_project")], pip_requirements=requirements,
                signature=mlflow.models.infer_signature(
                    refit_features.iloc[:10], pipeline.predict(refit_features.iloc[:10])
                ), input_example=refit_features.iloc[:5],
                metadata={"selection_metric": SELECTION_METRIC, "parent_search_run": parent_id},
            )
            reloaded = mlflow.sklearn.load_model(model_info.model_uri)
            if not np.allclose(reloaded.predict(test_features.iloc[:1000]), test_predictions[:1000],
                               rtol=1e-10, atol=1e-10):
                raise AssertionError("Logged pipeline reload changed predictions")
            version = mlflow.register_model(model_info.model_uri, MODEL_NAME)
            for key, value in {"search_id": tags["search_id"], "parent_run_id": parent_id,
                               "training_window": final_tags["training_window"],
                               "pinned_champion_version": str(champion.version)}.items():
                client.set_model_version_tag(MODEL_NAME, version.version, key, value)
            client.set_registered_model_alias(MODEL_NAME, CHALLENGER_ALIAS, version.version)
            final_run_id = final_run.info.run_id
        after = client.get_model_version_by_alias(MODEL_NAME, "champion")
        if after.version != champion.version:
            raise AssertionError("The champion alias moved; it must be changed manually")
        mlflow.log_params({"final_refit_run_id": final_run_id, "challenger_version": version.version,
                           "challenger_uri": f"models:/{MODEL_NAME}/{version.version}"})
        mlflow.log_metrics({key: value for key, value in comparison.items()})
        mlflow.set_tag("review_status", "awaiting_user_review")
        print(f"Challenger: models:/{MODEL_NAME}@{CHALLENGER_ALIAS} (version {version.version}); "
              f"champion stays version {champion.version}", flush=True)
        for subset in ["in_range", "all"]:
            print(f"May {subset} MAE: champion {comparison[f'champion_may_{subset}_mae']:.4f} | "
                  f"challenger {comparison[f'challenger_may_{subset}_mae']:.4f}", flush=True)
        return parent_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", help="Resume a parent search after a failed/interrupted run")
    args = parser.parse_args()
    run_recent_search(args.resume)


if __name__ == "__main__":
    main()
