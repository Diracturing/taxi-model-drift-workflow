import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge

from taxi_project.data import build_sample
from taxi_project.features import ZoneFallback, make_features, make_pipeline
from taxi_project.search import candidate_pipeline, candidates
from taxi_project.train import error_metrics, evaluation_metrics


def example_frame():
    return pd.DataFrame(
        {
            "tpep_pickup_datetime": pd.to_datetime(
                ["2019-01-01 23:00", "2019-01-02 01:00", "2019-01-03 12:00"]
            ),
            "PULocationID": [1, 264, 265],
            "DOLocationID": [2, 264, 265],
        }
    )


def test_pickup_features_and_zone_fallback():
    features = make_features(example_frame())
    assert features["hour"].tolist() == [23, 1, 12]
    assert features["weekday"].tolist() == [1, 2, 3]
    fallback = ZoneFallback().fit(features)
    incoming = features.copy()
    incoming.loc[0, "PULocationID"] = 999
    incoming.loc[0, "DOLocationID"] = np.nan
    mapped = fallback.transform(incoming)
    assert mapped["PULocationID"].tolist() == [264, 264, 265]
    assert mapped["DOLocationID"].tolist() == [264, 264, 265]
    assert 999 not in fallback.known_zones_["PULocationID"]


def test_pipeline_is_cloneable_and_handles_unseen_zones():
    features = make_features(example_frame())
    pipeline = make_pipeline(Ridge(alpha=1, solver="lsqr"), linear=True)
    pipeline.fit(features, [12, 15, 20])
    incoming = features.copy()
    incoming["PULocationID"] = 999
    assert np.isfinite(pipeline.predict(incoming)).all()
    assert not hasattr(clone(pipeline).named_steps["zone_fallback"], "known_zones_")


def test_search_has_100_distinct_balanced_configurations():
    configurations = candidates()
    assert len(configurations) == 100
    assert len({candidate["candidate_id"] for candidate in configurations}) == 100
    assert pd.Series([candidate["family"] for candidate in configurations]).value_counts().eq(20).all()
    assert len({(item["family"], str(sorted(item["parameters"].items())))
                for item in configurations}) == 100


@pytest.mark.parametrize("family", ["Ridge", "ElasticNet", "RandomForest", "ExtraTrees", "GradientBoosting"])
def test_each_family_fits_shared_sparse_pipeline(family):
    frame = pd.concat([example_frame()] * 30, ignore_index=True)
    features = make_features(frame)
    target = np.tile([12.0, 15.0, 20.0], 30)
    candidate = next(item for item in candidates() if item["family"] == family)
    pipeline = candidate_pipeline(candidate).fit(features, target)
    assert np.isfinite(pipeline.predict(features)).all()


def test_sampling_is_seeded_and_removes_wrong_dates_and_negative_durations():
    frame = example_frame()
    frame["tpep_dropoff_datetime"] = frame["tpep_pickup_datetime"] + pd.Timedelta(minutes=10)
    frame.loc[0, "tpep_pickup_datetime"] = pd.Timestamp("2018-12-31")
    frame.loc[1, "tpep_dropoff_datetime"] = pd.Timestamp("2019-01-01")
    sample = build_sample(frame, "2019-01")
    assert len(sample) == 1
    assert sample["duration_min"].tolist() == [10]
    pd.testing.assert_frame_equal(sample, build_sample(frame, "2019-01"))


def test_metrics_keep_extremes_visible_and_use_inclusive_bounds():
    metrics = evaluation_metrics([0, 1, 180, 1000], [1, 2, 179, 10], "validation")
    assert metrics["validation_all_rows"] == 4
    assert metrics["validation_in_range_rows"] == 2
    assert metrics["validation_in_range_mae"] == 1
    assert metrics["validation_in_range_bias"] == 0
    assert metrics["validation_all_mae"] > metrics["validation_in_range_mae"]
    with pytest.raises(ValueError, match="Nonfinite"):
        error_metrics([1, np.nan], [1, 2], "invalid")


def test_pipeline_skops_round_trip():
    import skops.io

    features = make_features(pd.concat([example_frame()] * 30, ignore_index=True))
    candidate = next(item for item in candidates() if item["family"] == "RandomForest")
    pipeline = candidate_pipeline(candidate).fit(features, np.tile([12.0, 15.0, 20.0], 30))
    serialized = skops.io.dumps(pipeline)
    reloaded = skops.io.loads(
        serialized, trusted=["taxi_project.features.ZoneFallback", "sklearn.tree._tree.Tree"]
    )
    np.testing.assert_allclose(reloaded.predict(features), pipeline.predict(features))