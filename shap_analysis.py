"""
SHAP global feature importance for the XGBoost surrogate (SI Figures S9/S10).

Uses XGBoost's native pred_contribs=True output, which returns TreeSHAP
contributions without depending on shap.TreeExplainer internals.

Two variants are produced:

  fig_shap_{FE,NH3}.png             all 12 features (kept for the record)
  fig_shap_{FE,NH3}_designvars.png  Cr and H2BDC dropped -- these are balance
                                    variables fixed by Cr = 100 - sum(secondary
                                    metals) and H2BDC = 100 - sum(linker groups),
                                    so they are linearly redundant with the
                                    remaining columns and attributing importance
                                    to them has no design meaning. The reduced
                                    variant is the one used in the SI.

Caveat printed at the end: the cumulative synthesis batches are themselves
correlated with performance, so these attributions describe the trained
surrogate and are not causal effects of individual composition variables.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor, DMatrix

from ml_utils import FEATURES, SEED, cv_evaluate

BALANCE = ["Cr", "H2BDC"]
DESIGN_FEATURES = [f for f in FEATURES if f not in BALANCE]

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "data", "dataset.csv")


def _surrogate(seed=SEED):
    return XGBRegressor(n_estimators=60, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        random_state=seed, n_jobs=1)


def _shap_importance(df, feats, tgt):
    m = _surrogate()
    X = df[feats].values
    m.fit(X, df[tgt].values)
    contrib = m.get_booster().predict(DMatrix(X, feature_names=feats),
                                      pred_contribs=True)
    return np.abs(contrib[:, :-1]).mean(0)  # final column is the bias term


def _plot(feats, mean_abs, tgt, path, title):
    order = np.argsort(mean_abs)
    plt.figure(figsize=(7, 5))
    plt.barh(np.array(feats)[order], mean_abs[order], color="#3B82B1")
    plt.xlabel("Mean |SHAP contribution|")
    plt.title(title, fontsize=11)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    df = pd.read_csv(DATA)
    rows = []
    for tgt in ("FE", "NH3"):
        label = "FE$_{NH_3}$" if tgt == "FE" else "NH$_3$ yield"

        full = _shap_importance(df, FEATURES, tgt)
        _plot(FEATURES, full, tgt, os.path.join(OUT, f"fig_shap_{tgt}.png"),
              f"XGBoost SHAP importance - {tgt}")

        design = _shap_importance(df, DESIGN_FEATURES, tgt)
        _plot(DESIGN_FEATURES, design, tgt,
              os.path.join(OUT, f"fig_shap_{tgt}_designvars.png"),
              f"XGBoost TreeSHAP importance - {label}\n"
              f"(design variables; Cr and H$_2$BDC balance terms excluded)")

        for f, v in zip(FEATURES, full):
            rows.append({"target": tgt, "variant": "all_features", "feature": f,
                         "mean_abs_shap": v})
        for f, v in zip(DESIGN_FEATURES, design):
            rows.append({"target": tgt, "variant": "design_only", "feature": f,
                         "mean_abs_shap": v})

    imp = pd.DataFrame(rows)
    imp.to_csv(os.path.join(OUT, "shap_importance.csv"), index=False)

    print("=== surrogate skill (5 x 5-fold CV) ===")
    for tgt in ("FE", "NH3"):
        for name, feats in (("all 12 features", FEATURES),
                            ("design variables", DESIGN_FEATURES)):
            cv = cv_evaluate(_surrogate, df[feats].values, df[tgt].values, n_repeats=5)
            print(f"  {tgt:4s} {name:18s} CV R2 = {cv['R2']:.3f} +/- {cv['R2_std']:.3f}")

    print("\n=== SHAP global importance (mean |SHAP|) ===")
    for tgt in ("FE", "NH3"):
        for variant in ("all_features", "design_only"):
            d = imp[(imp.target == tgt) & (imp.variant == variant)]
            d = d.sort_values("mean_abs_shap", ascending=False)
            top = ", ".join(f"{r.feature} {r.mean_abs_shap:.2f}" for r in d.head(6).itertuples())
            print(f"  [{tgt}][{variant}] {top}")

    print("\nCaveat: batch index alone (no chemistry) reaches CV R2 = 0.956 (NH3) and "
          "0.875 (FE), so the cumulative batches are confounded with performance; "
          "these attributions are descriptive of the surrogate, not causal.")
    print("\nwrote outputs/: fig_shap_{FE,NH3}.png, "
          "fig_shap_{FE,NH3}_designvars.png, shap_importance.csv")


if __name__ == "__main__":
    main()
