"""Compact, consistent plots for the drift notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors

from taxi_project.drift import REFERENCE
from taxi_project.features import make_features

COLORS = {
    "Training": "#555555", "Validation": "#0072b2", "Test": "#56b4e9",
    "2020-02": "#e8c13a", "2020-03": "#e69f00", "2020-04": "#d55e00", "2020-05": "#9b2d20",
}
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 100})


def color(name):
    return COLORS.get(name, "#999999")


def population_table(frames):
    rows = {
        name: {
            "trips": len(frame),
            "trips 1-180 min": int(frame["duration_min"].between(1, 180).sum()),
            "median duration": frame["duration_min"].median(),
        }
        for name, frame in frames.items()
    }
    table = pd.DataFrame(rows).T.astype({"trips": int, "trips 1-180 min": int})
    return table.round({"median duration": 2})


def category_shares(frames, feature, categories):
    shares = {}
    for name, frame in frames.items():
        counts = make_features(frame)[feature].value_counts(normalize=True)
        shares[name] = counts.reindex(categories, fill_value=0.0)
    return pd.DataFrame(shares)


def plot_time_distributions(shares_by_feature):
    fig, axes = plt.subplots(1, len(shares_by_feature), figsize=(13, 3.6), layout="constrained",
                             gridspec_kw={"width_ratios": [3, 2]})
    for axis, (feature, shares) in zip(axes, shares_by_feature.items()):
        for name in shares:
            axis.plot(shares.index, shares[name] * 100, marker="o" if feature == "weekday" else None,
                      lw=2.2 if name == REFERENCE else 1.4, color=color(name), label=name,
                      ls="--" if name == REFERENCE else "-")
        axis.set_xlabel(feature + (" (0 = Monday)" if feature == "weekday" else ""))
        axis.set_ylabel("share of trips (%)")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Pickup time distributions")
    return fig


def plot_zone_shifts(frames, zones, top=10):
    fig, axes = plt.subplots(1, len(zones), figsize=(13, 3.8), layout="constrained")
    reference = frames[REFERENCE]
    for axis, zone in zip(np.atleast_1d(axes), zones):
        ref = reference[zone].value_counts(normalize=True)
        april = frames["2020-04"][zone].value_counts(normalize=True)
        change = (april.reindex(ref.index.union(april.index), fill_value=0)
                  - ref.reindex(ref.index.union(april.index), fill_value=0)) * 100
        picked = change.reindex(change.abs().sort_values(ascending=False).index[:top])[::-1]
        axis.barh(picked.index.astype(str), picked.values,
                  color=np.where(picked.values > 0, color("2020-04"), color("Validation")))
        axis.set_xlabel("share change, April 2020 minus training (points)")
        axis.set_title(f"{zone}: zones with the largest shift (ID labels only)")
    return fig


def plot_heatmap(axis, table, title, fmt="{:.3f}", cmap="viridis", vmax=None, log_floor=None):
    values = table.to_numpy(dtype=float)
    if log_floor:
        norm = colors.LogNorm(vmin=log_floor, vmax=values.max())
    else:
        norm = colors.Normalize(vmin=0, vmax=values.max() if vmax is None else vmax)
    colormap = plt.get_cmap(cmap)
    axis.imshow(np.clip(values, log_floor or 0, None), aspect="auto", cmap=colormap, norm=norm)
    axis.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha="right")
    axis.set_yticks(range(table.shape[0]), table.index)
    axis.grid(False)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            red, green, blue, _ = colormap(norm(max(values[i, j], log_floor or 0)))
            dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.5
            axis.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=8,
                      color="white" if dark else "black")
    axis.set_title(title)


def plot_js_heatmap(js, floor):
    table = js.drop(index=REFERENCE).T
    table.insert(0, "sampling floor", floor)
    fig, axis = plt.subplots(figsize=(9, 3.2), layout="constrained")
    plot_heatmap(axis, table, "Input JS divergence vs training (bits, log colour scale)",
                 fmt="{:.4f}", cmap="magma_r", log_floor=1e-4)
    return fig


def plot_prediction_distributions(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    edges = np.arange(0, 46, 1.0)
    for name, values in predictions.items():
        style = {"color": color(name), "lw": 2.2 if name == REFERENCE else 1.4,
                 "ls": "--" if name == REFERENCE else "-"}
        counts = np.histogram(np.round(values, 6), bins=edges)[0]
        axes[0].plot(edges[:-1] + 0.5, counts / len(values) * 100, label=name, **style)
        ordered = np.sort(values)
        axes[1].plot(ordered, np.linspace(0, 1, len(ordered)), **style)
    axes[0].set(xlabel="predicted duration (min)", ylabel="share of trips (%)")
    axes[1].set(xlabel="predicted duration (min)", ylabel="cumulative share", xlim=(0, 45))
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Champion prediction distributions")
    return fig


def plot_prediction_distances(drift):
    table = drift.drop(index=REFERENCE)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    for axis, column, label in [(axes[0], "js_divergence", "prediction JS divergence (bits)"),
                                (axes[1], "wasserstein_min", "Wasserstein distance (minutes)")]:
        axis.bar(table.index, table[column], color=[color(name) for name in table.index])
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=30)
    return fig


def plot_missing_unseen(missing, unseen):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), layout="constrained")
    plot_heatmap(axes[0], missing.T, "Missing values (% of rows)", fmt="{:.2f}", cmap="Blues", vmax=1)
    plot_heatmap(axes[1], (unseen * 100).T, "Values unseen in training (% of rows)", fmt="{:.2f}",
                 cmap="Oranges")
    return fig


def plot_pca_variance(ratio, chosen):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    index = np.arange(1, len(ratio) + 1)
    axes[0].plot(index, ratio * 100, color=color(REFERENCE))
    axes[0].set(xlabel="component", ylabel="explained variance (%)", title="Individual")
    axes[1].plot(index, np.cumsum(ratio) * 100, color=color(REFERENCE))
    axes[1].set(xlabel="component", ylabel="cumulative variance (%)", title="Cumulative")
    for axis in axes:
        axis.axvline(chosen, color="#d55e00", ls="--", label=f"elbow: {chosen} components")
    axes[0].legend()
    return fig


def plot_reconstruction(losses):
    names = list(losses)
    means = np.array([losses[name].mean() for name in names])
    half_width = np.array([1.96 * losses[name].std() / np.sqrt(len(losses[name])) for name in names])
    reference = means[0]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), layout="constrained")
    axes[0].bar(names, means, yerr=half_width, color=[color(n) for n in names], capsize=3)
    axes[0].set_ylim(means.min() * 0.97, means.max() * 1.03)
    axes[0].set(ylabel="mean reconstruction loss (squared error)", title="Reconstruction loss")
    axes[1].bar(names, (means / reference - 1) * 100, color=[color(n) for n in names])
    axes[1].set(ylabel="% change vs held-out training", title="Relative to training reference")
    for axis in axes:
        axis.tick_params(axis="x", rotation=30)
    return fig


def plot_domain_scores(scores):
    names = list(scores.index)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    position = np.arange(len(names))
    for axis, metric, label, chance in [
        (axes[0], "auc", "ROC AUC (0.5 = indistinguishable)", 0.5),
        (axes[1], "log_loss", "log loss (0.693 = chance)", np.log(2)),
    ]:
        tone = [color(name) for name in names]
        axis.bar(position - 0.2, scores[f"train_{metric}"], 0.4, color=tone, alpha=0.4,
                 hatch="//", label="classifier-training (hatched)")
        axis.bar(position + 0.2, scores[f"holdout_{metric}"], 0.4, color=tone, label="holdout (solid)")
        axis.axhline(chance, color="black", ls=":", lw=1)
        axis.set_xticks(position, names, rotation=30)
        axis.set_ylabel(label)
    axes[0].set_ylim(0.4, 1)
    axes[1].set_ylim(0.4, 0.75)
    axes[0].legend(fontsize=8)
    return fig


def plot_performance(table_all, table_range):
    metrics = [("mae", "MAE"), ("median_abs_error", "Median abs. error"),
               ("rmse", "RMSE"), ("bias", "Bias (pred - actual)")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.5), layout="constrained")
    for row, (table, prefix, title) in enumerate(
        [(table_range, "in_range", "1-180 min"), (table_all, "all", "all trips")]
    ):
        for column, (key, label) in enumerate(metrics):
            axis = axes[row, column]
            values = table[f"{prefix}_{key}"]
            axis.bar(values.index, values.values, color=[color(n) for n in values.index])
            axis.axhline(0, color="black", lw=0.8)
            axis.set_title(f"{label} - {title}", fontsize=10)
            axis.tick_params(axis="x", rotation=45, labelsize=8)
            axis.set_ylabel("minutes")
    return fig


def plot_error_distributions(frames, predictions, names):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), layout="constrained")
    signed = []
    for name in names:
        target = frames[name]["duration_min"].to_numpy(dtype=float)
        keep = (target >= 1) & (target <= 180)
        error = predictions[name][keep] - target[keep]
        signed.append(np.clip(error, -40, 40))
        ordered = np.sort(np.abs(error))
        axes[0].plot(ordered, np.linspace(0, 1, len(ordered)), color=color(name), label=name)
        axes[0].set(xlim=(0, 30), xlabel="absolute error (min, actual 1-180 min)",
                ylabel="cumulative share of trips")
    axes[0].legend(fontsize=8, ncol=2)
    box = axes[1].boxplot(signed, tick_labels=names, showfliers=False, patch_artist=True)
    for patch, name in zip(box["boxes"], names):
        patch.set_facecolor(color(name))
        patch.set_alpha(0.7)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(ylabel="signed error, prediction - actual (min)")
    axes[1].tick_params(axis="x", rotation=30)
    return fig


def plot_search_overview(leaderboard, baseline_mae, champion_mae):
    order = leaderboard.groupby("family")["validation_MAE"].min().sort_values().index
    palette = ["#0072b2", "#009e73", "#d55e00", "#777777", "#b08b00"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    axes[0].boxplot([leaderboard.loc[leaderboard["family"].eq(f), "validation_MAE"] for f in order],
                    tick_labels=order)
    axes[0].axhline(baseline_mae, color="#d55e00", ls="--", label="Median baseline")
    axes[0].axhline(champion_mae, color="#009e73", ls=":", lw=2,
                    label="Pinned 2019 champion (not fitted on 2020)")
    axes[0].set(title="April 2020 validation MAE: 20 configurations per family",
                ylabel="MAE (minutes)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8)
    for family, tone in zip(order, palette):
        part = leaderboard.loc[leaderboard["family"].eq(family)]
        axes[1].scatter(part["training_MAE"], part["validation_MAE"], color=tone, label=family,
                        alpha=0.8)
    low = min(leaderboard["training_MAE"].min(), leaderboard["validation_MAE"].min())
    high = max(leaderboard["training_MAE"].max(), leaderboard["validation_MAE"].max())
    axes[1].plot([low, high], [low, high], color="#777777", ls="--")
    axes[1].set(title="Training (Feb-Mar) versus validation (Apr)",
                xlabel="Training MAE (minutes)", ylabel="Validation MAE (minutes)")
    axes[1].legend(fontsize=8)
    return fig


def plot_champion_challenger(target, predictions):
    keep = (target >= 1) & (target <= 180)
    tones = {"Champion (2019)": "#555555", "Challenger (2020)": "#d55e00"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    signed = []
    for name, values in predictions.items():
        error = values[keep] - target[keep]
        ordered = np.sort(np.abs(error))
        axes[0].plot(ordered, np.linspace(0, 1, len(ordered)), color=tones[name], label=name)
        signed.append(np.clip(error, -40, 40))
    axes[0].set(xlim=(0, 30), xlabel="absolute error (min, actual 1-180 min)",
                ylabel="cumulative share of trips", title="May 2020: identical rows")
    axes[0].legend()
    box = axes[1].boxplot(signed, tick_labels=list(predictions), showfliers=False, patch_artist=True)
    for patch, name in zip(box["boxes"], predictions):
        patch.set_facecolor(tones[name])
        patch.set_alpha(0.7)
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(ylabel="signed error, prediction - actual (min)", title="Bias and spread")
    return fig
