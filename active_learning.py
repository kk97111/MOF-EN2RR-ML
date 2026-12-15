"""
Active-learning engine + retrospective replay (paper section "Acquisition
function and intelligent sampling").

Implements the acquisition scheme described in the paper:
  * Ensemble predictive uncertainty sigma(x) via bootstrap aggregation (bagging):
        sigma(x) = sqrt( 1/(M-1) * sum_m (y_hat_m(x) - mean_m)^2 )
  * Exploitation target  : mu(x)                       (predicted mean)
  * Exploration target   : sigma(x)                    (predictive std)
  * UCB acquisition      : alpha(x) = mu(x) + lambda*sigma(x), lambda = 0.1
  * Dual-objective fitness: J = a*FE + (1-a)*NH3, a ~ 0.1 (weights toward NH3)

Because all 78 experimental outcomes are known, we replay the loop
retrospectively: start from the initial 49-MOF screening set, and at each
round let the acquisition function pick the next batch from the remaining
pool. The initial set is iterations 0-4 (pristine baseline + composition
survey, 49 samples); the 29 ML-guided samples (iterations 5-9) are the pool. We compare AL against a random-sampling baseline by the best fitness
discovered so far (does AL reach sample 87 / OH15-Fe5Al8Cr87 faster?).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from xgboost import XGBRegressor

from ml_utils import FEATURES, SEED

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "data", "dataset.csv")

LAMBDA = 0.1     # UCB exploration weight
ALPHA = 0.1      # fitness weight on FE; (1-ALPHA) on NH3 -> weighted to NH3
M = 10           # ensemble members (bootstrap resamples)
BATCH = 6        # candidates proposed per round
INITIAL_MAX_ITER = 4   # iterations 0-4 = pristine + initial 49-MOF composition survey


def _base():
    return XGBRegressor(n_estimators=40, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8,
                        random_state=SEED, n_jobs=1)


def ensemble_predict(Xtr, ytr, Xq, rng):
    """Bagging ensemble -> (mean, std) over M bootstrap members."""
    preds = np.zeros((M, len(Xq)))
    n = len(Xtr)
    for m in range(M):
        idx = rng.integers(0, n, n)
        mdl = _base()
        mdl.fit(Xtr[idx], ytr[idx])
        preds[m] = mdl.predict(Xq)
    return preds.mean(0), preds.std(0, ddof=1)


def fitness(nh3, fe):
    return ALPHA * fe + (1 - ALPHA) * nh3


def replay(df, strategy, seed):
    """One retrospective campaign. strategy in {'al','random'}.
    Returns best-fitness-so-far after each round and round sample-87 was found."""
    rng = np.random.default_rng(seed)
    pool = df[df.iteration <= INITIAL_MAX_ITER].index.tolist()   # initial 49 samples
    cand = df[df.iteration > INITIAL_MAX_ITER].index.tolist()    # 29 to be acquired
    true_fit = pd.Series(fitness(df["NH3"].values, df["FE"].values), index=df.index)
    best_hist = [true_fit[pool].max()]
    found_87 = None
    rnd = 0
    while cand:
        rnd += 1
        if strategy == "random":
            pick = list(rng.choice(cand, min(BATCH, len(cand)), replace=False))
        else:
            Xtr = df.loc[pool, FEATURES].values
            Xq = df.loc[cand, FEATURES].values
            mu_n, sd_n = ensemble_predict(Xtr, df.loc[pool, "NH3"].values, Xq, rng)
            mu_f, sd_f = ensemble_predict(Xtr, df.loc[pool, "FE"].values, Xq, rng)
            mu_J = fitness(mu_n, mu_f)
            sd_J = fitness(sd_n, sd_f)              # propagate uncertainty to fitness
            acq = mu_J + LAMBDA * sd_J              # UCB
            order = np.argsort(acq)[::-1][:BATCH]
            pick = [cand[i] for i in order]
        pool += pick
        cand = [c for c in cand if c not in pick]
        best_hist.append(true_fit[pool].max())
        if found_87 is None and 87 in df.loc[pick, "sample"].values:
            found_87 = rnd
    return best_hist, found_87


def main():
    df = pd.read_csv(DATA).set_index("sample", drop=False)

    al_hist, al_87 = replay(df, "al", SEED)
    rnd_curves = []
    rnd_87 = []
    for s in range(20):
        h, f = replay(df, "random", 1000 + s)
        rnd_curves.append(h)
        rnd_87.append(f if f is not None else np.nan)
    rnd_curves = np.array(rnd_curves)

    rounds = np.arange(len(al_hist))
    plt.figure(figsize=(7, 5))
    plt.plot(rounds, al_hist, "o-", c="C3", lw=2, label="Active learning (UCB)")
    plt.plot(rounds, rnd_curves.mean(0), "s--", c="C0",
             label="Random sampling (mean of 20)")
    plt.fill_between(rounds, rnd_curves.min(0), rnd_curves.max(0),
                     color="C0", alpha=0.15, label="Random min-max")
    plt.xlabel("AL round")
    plt.ylabel("Best fitness J discovered so far")
    plt.title("Retrospective active-learning replay")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_al_replay.png"), dpi=150)
    plt.close()

    summ = pd.DataFrame({
        "round": rounds,
        "AL_best_J": np.round(al_hist, 2),
        "random_best_J_mean": np.round(rnd_curves.mean(0), 2),
    })
    summ.to_csv(os.path.join(OUT, "al_replay.csv"), index=False)
    print("=== Active-learning retrospective replay ===")
    print(summ.to_string(index=False))
    print(f"\nbest catalyst (sample 87) first proposed by AL at round: {al_87}")
    print(f"random baseline mean round to find sample 87: "
          f"{np.nanmean(rnd_87):.1f} (n found = {np.sum(~np.isnan(rnd_87))}/20)")
    print("\nwrote outputs/: fig_al_replay.png, al_replay.csv")


if __name__ == "__main__":
    main()
