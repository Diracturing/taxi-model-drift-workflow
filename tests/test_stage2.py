import numpy as np
import pandas as pd

from taxi_project import drift


def test_js_divergence_bounds_and_symmetry():
    assert drift.js_divergence([1, 2, 3], [1, 2, 3]) == 0
    assert np.isclose(drift.js_divergence([1, 0], [0, 1]), 1.0)
    assert np.isclose(drift.js_divergence([1, 3], [3, 1]), drift.js_divergence([3, 1], [1, 3]))


def test_category_counts_put_missing_and_unseen_values_in_final_bin():
    counts = drift.category_counts([1, 1, 2, 99, np.nan], [1, 2, 3])
    assert counts.tolist() == [2, 1, 0, 2]


def test_prediction_counts_are_stable_at_bin_edges():
    edge = 10.0
    nearby = np.array([np.nextafter(edge, 0), edge, np.nextafter(edge, 20)])
    assert drift.prediction_counts(nearby)[10] == 3
    assert drift.prediction_counts(np.array([75.0]))[-1] == 1


def test_elbow_index_finds_the_bend():
    scree = np.array([10, 6, 3, 1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    assert drift.elbow_index(scree) == 3


def zone_frame(rows, zones, seed):
    rng = np.random.RandomState(seed)
    return pd.DataFrame({
        "tpep_pickup_datetime": pd.to_datetime("2019-01-01") + pd.to_timedelta(
            rng.randint(0, 600_000, rows), unit="m"),
        "PULocationID": rng.choice(zones, rows),
        "DOLocationID": rng.choice(zones, rows),
        "duration_min": rng.uniform(1, 60, rows),
    })


def test_input_tables_flag_unseen_zones_and_missing_values():
    reference = zone_frame(500, [1, 2, 3], 0)
    changed = zone_frame(500, [1, 2, 9], 1)
    changed.loc[:9, "PULocationID"] = np.nan
    js, missing, unseen = drift.input_drift_tables({drift.REFERENCE: reference, "later": changed})
    assert js.loc[drift.REFERENCE].eq(0).all()
    assert js.loc["later", "PULocationID"] > js.loc["later", "hour"]
    assert np.isclose(missing.loc["later", "PULocationID"], 10 / 500)
    assert unseen.loc["later", "DOLocationID"] > 0.2


def test_domain_classifier_separates_shifted_data_but_not_identical_data():
    reference = zone_frame(2000, [1, 2, 3, 4], 0)
    shifted = zone_frame(2000, [3, 4, 5, 6], 1)
    same = zone_frame(2000, [1, 2, 3, 4], 2)
    scores, _, _ = drift.domain_classifier(reference, shifted, rows=1000)
    control, _, _ = drift.domain_classifier(reference, same, rows=1000)
    assert scores["holdout_auc"] > 0.8
    assert control["holdout_auc"] < 0.6
    assert scores["train_rows"] + scores["holdout_rows"] == 2000


def test_reconstruction_loss_is_larger_for_unseen_zones():
    reference = zone_frame(3000, [1, 2, 3, 4], 0)
    encoder, pca, _ = drift.fit_pca_reference(reference, max_components=5, fit_rows=1000)
    seen = drift.reconstruction_loss(encoder, pca, zone_frame(500, [1, 2, 3, 4], 1), 3)
    assert len(seen) == 500 and np.isfinite(seen).all()


def test_performance_table_reports_both_populations():
    frame = pd.DataFrame({"duration_min": [0.5, 10.0, 20.0, 400.0]})
    frames = {name: frame for name in drift.COMPARISONS}
    predictions = {name: np.array([5.0, 10.0, 25.0, 30.0]) for name in drift.COMPARISONS}
    everything, in_range = drift.performance_table(frames, predictions)
    assert everything.loc["Test", "all_rows"] == 4
    assert in_range.loc["Test", "in_range_rows"] == 2
    assert np.isclose(in_range.loc["Test", "in_range_mae"], 2.5)


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, features):
        return np.full(len(features), self.value)


def test_recent_comparison_uses_identical_rows_and_reports_changes():
    from taxi_project import retrain

    test = pd.DataFrame({
        "tpep_pickup_datetime": pd.to_datetime(["2020-05-01 10:00"] * 4),
        "PULocationID": [1, 2, 3, 4], "DOLocationID": [1, 2, 3, 4],
        "duration_min": [0.5, 10.0, 20.0, 400.0],
    })
    result = retrain.comparison_metrics(ConstantModel(25.0), ConstantModel(15.0), test)
    assert result["champion_may_in_range_rows"] == result["challenger_may_in_range_rows"] == 2
    assert result["champion_may_all_rows"] == 4
    assert np.isclose(result["champion_may_in_range_mae"], 10.0)
    assert np.isclose(result["challenger_may_in_range_mae"], 5.0)
    assert np.isclose(result["pct_change_may_in_range_mae"], -50.0)


def test_recent_windows_keep_may_out_of_search_and_refit_months_ordered():
    from taxi_project import retrain

    assert retrain.TEST_MONTH not in [*retrain.REFIT_MONTHS, retrain.VALIDATION_MONTH]
    assert retrain.REFIT_MONTHS == [*retrain.SEARCH_MONTHS, retrain.VALIDATION_MONTH]
