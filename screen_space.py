"""
Screen the combinatorial MOF design space (SI Table S2, 6,016 candidates)
with the XGBoost surrogate trained on the full 78-sample dataset,
and rank by the dual-objective fitness. Check that the experimentally
identified champion OH15-Fe5Al8Cr87 (sample 87) emerges at the top.

Design space (Table S2 rules, using the experimentally realizable levels):
  node metals : up to 3 of {Fe,Al,Mg,Sn,Co} at fractions {5,10,15} each;
                remainder Cr (charge balance / sum=100)
  linker R    : 0 or 1 of {Br,OH,(OH)2,NH2,NO2} at fraction {5,10,15};
                remainder H2BDC
Enumerating these rules gives 376 node x 16 linker configurations = 6,016
candidates; the enumeration is exhaustive and reproducible.
"""
import os
import itertools
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from ml_utils import FEATURES, SEED
from active_learning import ALPHA, fitness

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(HERE, "data", "dataset.csv")

METALS = ["Fe", "Al", "Mg", "Sn", "Co"]
GROUPS = ["Br", "OH", "OH2", "NH2", "NO2"]
LEVELS = [5, 10, 15]


def enumerate_space():
    rows = []
    # metal part: choose 0..3 metals, each at a level, remainder Cr
    metal_cfgs = [{}]
    for k in (1, 2, 3):
        for combo in itertools.combinations(METALS, k):
            for lv in itertools.product(LEVELS, repeat=k):
                if sum(lv) <= 95:                       # keep Cr >= 5
                    metal_cfgs.append(dict(zip(combo, lv)))
    # linker part: 0 or 1 group at a level, remainder H2BDC
    linker_cfgs = [{}]
    for g in GROUPS:
        for lv in LEVELS:
            linker_cfgs.append({g: lv})

    for mc in metal_cfgs:
        cr = 100 - sum(mc.values())
        for lc in linker_cfgs:
            h2 = 100 - sum(lc.values())
            row = {f: 0 for f in FEATURES}
            row["Cr"] = cr
            row["H2BDC"] = h2
            row.update(mc)
            row.update(lc)
            rows.append(row)
    return pd.DataFrame(rows)[FEATURES].drop_duplicates().reset_index(drop=True)


def main():
    df = pd.read_csv(DATA)
    X = df[FEATURES].values
    models = {}
    for tgt in ("NH3", "FE"):
        m = XGBRegressor(n_estimators=60, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8,
                         random_state=SEED, n_jobs=1)
        m.fit(X, df[tgt].values)
        models[tgt] = m

    space = enumerate_space()
    print(f"design-space size (realizable {{5,10,15}} grid): {len(space):,} candidates")
    pn = models["NH3"].predict(space[FEATURES].values)
    pf = models["FE"].predict(space[FEATURES].values)
    space["pred_NH3"] = pn
    space["pred_FE"] = pf
    space["pred_fitness"] = fitness(pn, pf)
    ranked = space.sort_values("pred_fitness", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))

    top = ranked.head(20)
    cols = ["rank", "Cr", "Fe", "Al", "Mg", "Sn", "Co", "OH", "Br", "NH2", "NO2",
            "OH2", "pred_NH3", "pred_FE", "pred_fitness"]
    print("\n=== Top-20 screened candidates (by predicted fitness) ===")
    print(top[cols].round(1).to_string(index=False))
    ranked.to_csv(os.path.join(OUT, "screen_ranked.csv"), index=False)

    # where does the real champion (sample 87: Cr87 Fe5 Al8 OH15) land?
    champ = (ranked.Cr == 87) & (ranked.Fe == 5) & (ranked.Al == 8) & (ranked.OH == 15)
    if champ.any():
        r = int(ranked.loc[champ, "rank"].iloc[0])
        print(f"\nOH15-Fe5Al8Cr87 (sample 87) screen rank: {r} / {len(ranked)} "
              f"(top {100*r/len(ranked):.2f}%)")
    else:
        print("\nOH15-Fe5Al8Cr87 not in the discrete grid (Al=8 off-grid).")
        near = ranked[(ranked.OH == 15) & (ranked.Fe.isin([5, 10])) & (ranked.Al.isin([5, 10, 15]))]
        print("nearest OH15 + Fe + Al candidates (top of grid):")
        print(near.head(5)[cols].round(1).to_string(index=False))
    print("\nwrote outputs/: screen_ranked.csv")


if __name__ == "__main__":
    main()
