"""Shared utilities: feature/target definitions, model factory, metrics, CV."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedKFold
from xgboost import XGBRegressor

FEATURES = ["Cr", "Fe", "Al", "Mg", "Sn", "Co", "H2BDC", "Br", "OH", "OH2", "NH2", "NO2"]
TARGETS = ["NH3", "FE"]
SEED = 42


def make_models():
    """Five regressors benchmarked in the paper. Scaling pipelines where it matters."""
    return {
        "RandomForest": RandomForestRegressor(
            n_estimators=20, max_depth=None, min_samples_leaf=1,
            random_state=SEED, n_jobs=1),
        "DecisionTree": DecisionTreeRegressor(max_depth=6, random_state=SEED),
        "SVM": make_pipeline(StandardScaler(), SVR(C=100.0, gamma="scale", epsilon=0.5)),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(32,), activation="relu",
                         alpha=1e-3, max_iter=50, early_stopping=True,
                         validation_fraction=0.2, n_iter_no_change=20,
                         random_state=SEED)),
        "XGBoost": XGBRegressor(
            n_estimators=30, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            random_state=SEED, n_jobs=1),
    }


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rho = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-12 else float("nan")
    return {"MSE": mse, "RMSE": rmse, "R2": r2, "rho": rho}


def cv_evaluate(model_factory, X, y, n_splits=5, n_repeats=1, seed=SEED):
    """Repeated K-fold CV. Returns pooled out-of-fold metrics + error bars.

    For each repeat we build a full out-of-fold prediction vector and score it,
    giving one R2/rho per repeat; the reported metric is the mean over repeats
    and *_std is the std over repeats (stable error bars for the figures).
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    rep_r2, rep_rho = [], []
    oof_accum = np.zeros(len(y))
    for r in range(n_repeats):
        kf = RepeatedKFold(n_splits=n_splits, n_repeats=1, random_state=seed + r)
        oof = np.zeros(len(y))
        for tr, te in kf.split(X):
            m = model_factory()
            m.fit(X[tr], y[tr])
            oof[te] = m.predict(X[te])
        fm = metrics(y, oof)
        rep_r2.append(fm["R2"])
        rep_rho.append(fm["rho"])
        oof_accum += oof
    oof_mean = oof_accum / n_repeats
    out = metrics(y, oof_mean)            # pooled metrics on averaged OOF
    out["R2"] = float(np.mean(rep_r2))    # mean per-repeat R2 (matches error bar)
    out["rho"] = float(np.mean(rep_rho))
    out["R2_std"] = float(np.std(rep_r2))
    out["rho_std"] = float(np.std(rep_rho))
    out["oof"] = oof_mean
    return out


def train_metrics(model_factory, X, y):
    """In-sample (training) metrics -- to expose optimism vs CV."""
    m = model_factory()
    m.fit(np.asarray(X, float), np.asarray(y, float))
    return metrics(y, m.predict(np.asarray(X, float)))
