"""
Reproduce the iteration-evolution results (paper Figures 2 and 3, SI Table S3)
from the experimental performance data and iteration labels.

Convention
----------
The model "at iteration k" is trained and cross-validated on all data
accumulated through experimental iteration k. Iteration 0 is the pristine/baseline
sample and is included in the cumulative pool, but it is not reported as a
standalone ML benchmark because it has only one sample. Reported pools are
therefore iteration 1 through the maximum iteration in the data.

For every pool we run repeated 5-fold CV (N_REPEATS independent split sets) and
record the mean out-of-fold R2, Pearson rho, MSE, RMSE, the standard deviation
across repeats (the error bars plotted in Figure 2) and the in-sample (train)
R2 to expose optimism.

A single 5-fold split yields no dispersion estimate at all, so N_REPEATS must
stay above 1 for the Figure 2 error bars to mean anything.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning

from ml_utils import FEATURES, TARGETS, make_models, cv_evaluate, train_metrics

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "data", "dataset.csv")

N_REPEATS = 5

MODEL_ORDER = ["RandomForest", "DecisionTree", "SVM", "MLP", "XGBoost"]
PLOT_MODEL_ORDER = ["RandomForest", "DecisionTree", "SVM", "XGBoost"]
MODEL_COLORS = {
    "RandomForest": "#4C78A8",
    "DecisionTree": "#F58518",
    "SVM": "#54A24B",
    "XGBoost": "#7E62A3",
}


def cumulative_pools(df):
    """Reported iteration -> max experimental iteration included in the pool."""
    labels = sorted(int(x) for x in df["iteration"].dropna().unique())
    return {label: label for label in labels if label > 0}


def run():
    df = pd.read_csv(DATA)
    rows = []
    for it, maxit in cumulative_pools(df).items():
        sub = df[df["iteration"] <= maxit]
        X = sub[FEATURES].values
        for tgt in TARGETS:
            y = sub[tgt].values
            for name in MODEL_ORDER:
                fac = lambda n=name: make_models()[n]
                cv = cv_evaluate(fac, X, y, n_repeats=N_REPEATS)
                tr = train_metrics(fac, X, y)
                rows.append({
                    "iteration": it, "pool_size": len(sub), "target": tgt,
                    "model": name,
                    "R2": cv["R2"], "rho": cv["rho"],
                    "MSE": cv["MSE"], "RMSE": cv["RMSE"],
                    "R2_std": cv["R2_std"], "rho_std": cv["rho_std"],
                    "train_R2": tr["R2"],
                })
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(OUT, "iteration_metrics.csv"), index=False)

    _table_s3(res)
    _fig2(res)
    _fig3(res)
    _print_summary(res)
    return res


def _table_s3(res):
    """Best model per transition with R2(rho) and relative improvement (paper Table S3)."""
    out = []
    for tgt in TARGETS:
        iterations = sorted(res.loc[res.target == tgt, "iteration"].unique())
        for a, b in zip(iterations[:-1], iterations[1:]):
            sa = res[(res.target == tgt) & (res.iteration == a)]
            sb = res[(res.target == tgt) & (res.iteration == b)]
            best = sb.loc[sb["R2"].idxmax(), "model"]
            r2a = sa[sa.model == best]["R2"].values[0]
            r2b = sb[sb.model == best]["R2"].values[0]
            rhoa = sa[sa.model == best]["rho"].values[0]
            rhob = sb[sb.model == best]["rho"].values[0]
            out.append({
                "target": tgt, "transition": f"{a}->{b}", "best_model": best,
                "R2": round(r2b, 3), "rho": round(rhob, 3),
                "R2_std": round(sb[sb.model == best]["R2_std"].values[0], 3),
                "dR2_%": round(100 * (r2b - r2a) / abs(r2a), 1) if r2a else np.nan,
                "drho_%": round(100 * (rhob - rhoa) / abs(rhoa), 1) if rhoa else np.nan,
            })
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(OUT, "table_s3.csv"), index=False)
    print("\n=== Table S3 (recomputed) ===")
    print(t.to_string(index=False))


def _fig2(res):
    # a shared lower limit that clears the lowest error bar, so no bar or whisker
    # is silently truncated (DecisionTree turns negative on the small FE pools)
    plotted = res[res.model.isin(PLOT_MODEL_ORDER)]
    lo = (plotted["R2"] - plotted["R2_std"]).min()
    y_bottom = min(0.0, np.floor(lo * 10) / 10 - 0.05)

    fig, axes = plt.subplots(1, 2, figsize=(12.89, 5.9), sharey=True)
    for ax, tgt, lab in zip(axes, ["FE", "NH3"], ["a) FE$_{NH_3}$", "b) NH$_3$ yield"]):
        sub = res[res.target == tgt]
        iterations = sorted(sub["iteration"].unique())
        x = np.array(iterations)
        w = 0.18
        for i, name in enumerate(PLOT_MODEL_ORDER):
            d = sub[sub.model == name].sort_values("iteration")
            ax.bar(x + (i - 2) * w, d["R2"], w, yerr=d["R2_std"],
                   capsize=2, label=name, color=MODEL_COLORS[name], edgecolor="white", linewidth=0.4)
        ax.set_xticks(x)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(f"CV R$^2$ (mean of {N_REPEATS} repeats)" if ax is axes[0] else "")
        ax.set_title(lab)
        ax.set_ylim(y_bottom, 1.02)
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
        if y_bottom < 0:
            ax.axhline(0, ls="-", c="#666666", lw=0.8)
        ax.axhline(sub["R2"].max(), ls="-", c="r", lw=0.8, alpha=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, "fig2_evolution.png"), dpi=100)
    plt.close(fig)


def _fig3(res):
    fig, axes = plt.subplots(1, 2, figsize=(12.89, 5.9))
    for ax, tgt, lab in zip(axes, ["FE", "NH3"], ["FE$_{NH_3}$", "NH$_3$ yield"]):
        rows = []
        sub = res[res.target == tgt]
        iterations = sorted(sub["iteration"].unique())
        for a, b in zip(iterations[:-1], iterations[1:]):
            sa = sub[sub.iteration == a]
            sb = sub[sub.iteration == b]
            best = sb.loc[sb["R2"].idxmax(), "model"]
            r2a = sa[sa.model == best]["R2"].values[0]
            r2b = sb[sb.model == best]["R2"].values[0]
            rhoa = sa[sa.model == best]["rho"].values[0]
            rhob = sb[sb.model == best]["rho"].values[0]
            rows.append((f"{a}→{b}", best,
                         100 * (r2b - r2a) / abs(r2a) if r2a else np.nan,
                         100 * (rhob - rhoa) / abs(rhoa) if rhoa else np.nan))
        x = np.arange(len(rows))
        w = 0.34
        d_r2 = [r[2] for r in rows]
        d_rho = [r[3] for r in rows]
        ax.bar(x - w / 2, d_r2, w, label="ΔR$^2$", color="#4C78A8", edgecolor="white", linewidth=0.4)
        ax.bar(x + w / 2, d_rho, w, label="Δρ", color="#F58518", edgecolor="white", linewidth=0.4)
        ax.axhline(10, ls="--", c="g", lw=1, label="10% threshold")
        ax.axhline(5, ls="--", c="r", lw=1, label="5% threshold")
        ax.axhline(0, ls="-", c="#666666", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([r[0] for r in rows], fontsize=8)
        ax.set_ylabel("Relative improvement (%)")
        ax.set_title(lab)
        ax.set_ylim(-60, 100)
        for xi, (_, best, _, _) in zip(x, rows):
            ax.text(xi, -57, best.replace("RandomForest", "RF").replace("DecisionTree", "DT"),
                    ha="center", va="bottom", fontsize=7, rotation=90, color="#444444")
        ax.grid(axis="y", color="#dddddd", linewidth=0.7)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    fig.legend(uniq.values(), uniq.keys(), fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.99), frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(OUT, "fig3_relative.png"), dpi=100)
    plt.close(fig)


def _print_summary(res):
    print("\n=== XGBoost CV vs train R2 (optimism check) ===")
    xgb = res[res.model == "XGBoost"]
    for tgt in TARGETS:
        d = xgb[xgb.target == tgt].sort_values("iteration")
        print(f"\n[{tgt}]")
        print(d[["iteration", "pool_size", "R2", "rho", "train_R2"]]
              .to_string(index=False))


if __name__ == "__main__":
    run()
    print("\nwrote outputs/: iteration_metrics.csv, table_s3.csv, "
          "fig2_evolution.png, fig3_relative.png")
