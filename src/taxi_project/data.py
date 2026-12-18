"""Reproducible monthly sampling and time-based evaluation populations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
TRAIN_MONTHS = ["2019-01", "2019-02", "2019-03"]
VALIDATION_MONTH = "2019-04"
TEST_MONTH = "2019-05"
DRIFT_MONTHS = ["2020-02", "2020-03", "2020-04", "2020-05"]
SEED = 42
SAMPLE_ROWS = 150_000
INPUT_COLUMNS = ["tpep_pickup_datetime", "PULocationID", "DOLocationID"]
RAW_COLUMNS = [*INPUT_COLUMNS, "tpep_dropoff_datetime"]


def build_sample(frame, month, rows=SAMPLE_ROWS, seed=SEED):
    start = pd.Timestamp(f"{month}-01")
    valid_month = frame["tpep_pickup_datetime"].between(
        start, start + pd.offsets.MonthBegin(1), inclusive="left"
    )
    candidates = frame.loc[valid_month]
    candidates = candidates.loc[
        ~(candidates["tpep_dropoff_datetime"] < candidates["tpep_pickup_datetime"])
    ]
    sample = candidates.sample(n=min(rows, len(candidates)), random_state=seed)
    sample = sample.sort_values("tpep_pickup_datetime").reset_index(drop=True)
    sample["duration_min"] = (
        sample["tpep_dropoff_datetime"] - sample["tpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    return sample


def prepare(months, root=ROOT):
    for month in months:
        destination = root / "data" / "sampled" / f"yellow_{month}.parquet"
        if destination.exists():
            print(f"Using cached sample: {month}", flush=True)
            continue
        raw_path = root / "data" / "raw" / f"yellow_tripdata_{month}.parquet"
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if not raw_path.exists():
            url = f"https://d37ci6vzurychx.cloudfront.net/trip-data/{raw_path.name}"
            temporary = raw_path.with_suffix(".part")
            with requests.get(url, stream=True, timeout=120) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        handle.write(chunk)
            temporary.replace(raw_path)
        sample = build_sample(pd.read_parquet(raw_path, columns=RAW_COLUMNS), month)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(destination, index=False)
        print(f"Prepared {month}: {len(sample):,} trips", flush=True)


def load_month(month, root=ROOT):
    path = root / "data" / "sampled" / f"yellow_{month}.parquet"
    frame = pd.read_parquet(path, columns=[*INPUT_COLUMNS, "duration_min"])
    if not len(frame) or not np.isfinite(frame["duration_min"].to_numpy(dtype=float)).all():
        raise ValueError(f"Empty sample or nonfinite duration labels in {month}")
    pickup = pd.to_datetime(frame["tpep_pickup_datetime"])
    if not pickup.dt.strftime("%Y-%m").eq(month).all():
        raise ValueError(f"Wrong-month or missing pickup timestamps in {month}")
    return frame.reset_index(drop=True)


def file_identity(month, root=ROOT):
    path = root / "data" / "sampled" / f"yellow_{month}.parquet"
    return {
        "file": str(path.relative_to(root)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    everything = [*TRAIN_MONTHS, VALIDATION_MONTH, TEST_MONTH, *DRIFT_MONTHS]
    parser.add_argument("--months", nargs="+", default=everything)
    args = parser.parse_args()
    prepare(args.months)


if __name__ == "__main__":
    main()