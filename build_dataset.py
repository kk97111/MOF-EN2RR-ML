"""
Build the master dataset.

X (composition, 12 features) comes from the composition tables in the SI
(Tables S1 and S4), transcribed in data/compositions.py; y (NH3 yield, FE) and
the iteration labels come from data/performance.csv. The two are joined on
sample number.

Outputs:
  data/dataset.csv      -- clean joined dataset (one row per MOF)
  prints a validation report (row counts, composition-sum checks, join check)
"""
import os
import sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data"))
from compositions import COMP, COLS  # noqa: E402

PERF = os.path.join(HERE, "data", "performance.csv")
OUT = os.path.join(HERE, "data", "dataset.csv")

METALS = ["Cr", "Fe", "Al", "Mg", "Sn", "Co"]
LINKERS = ["H2BDC", "Br", "OH", "OH2", "NH2", "NO2"]


def load_performance():
    df = pd.read_csv(PERF)
    missing_cols = {"sample", "NH3", "FE", "iteration"} - set(df.columns)
    if missing_cols:
        raise ValueError(f"performance.csv is missing column(s): {sorted(missing_cols)}")
    df = df.dropna(subset=["sample"]).copy()
    df["sample"] = df["sample"].astype(int)
    if df["iteration"].isna().any():
        missing = df.loc[df["iteration"].isna(), "sample"].tolist()
        raise ValueError(f"Missing iteration value(s) for sample(s): {missing}")
    df["iteration"] = df["iteration"].astype(int)
    return df[["sample", "iteration", "NH3", "FE"]]


def main():
    comp = pd.DataFrame(
        [[s] + v for s, v in sorted(COMP.items())],
        columns=["sample"] + COLS,
    )

    perf = load_performance()

    # --- validation: composition sums ---
    msum = comp[METALS].sum(axis=1)
    lsum = comp[LINKERS].sum(axis=1)
    bad_m = comp.loc[msum != 100, ["sample"] + METALS]
    bad_l = comp.loc[lsum != 100, ["sample"] + LINKERS]
    print("=== composition sum check ===")
    print(f"metals !=100 : {len(bad_m)} row(s)")
    if len(bad_m):
        print(bad_m.to_string(index=False))
    print(f"linker !=100 : {len(bad_l)} row(s)")
    if len(bad_l):
        print(bad_l.to_string(index=False))

    # --- validation: join coverage ---
    cs, ps = set(comp["sample"]), set(perf["sample"])
    print("\n=== join check ===")
    print(f"composition samples : {len(cs)}")
    print(f"performance samples : {len(ps)}")
    print(f"comp-only (no y)    : {sorted(cs - ps)}")
    print(f"perf-only (no X)    : {sorted(ps - cs)}")

    df = comp.merge(perf, on="sample", how="inner").sort_values("sample")
    df = df[["sample", "iteration"] + COLS + ["NH3", "FE"]]
    df.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}  ({df.shape[0]} rows x {df.shape[1]} cols)")
    print("\nper-iteration counts:")
    print(df["iteration"].value_counts().sort_index().to_string())
    print("\nbest NH3 row:")
    print(df.loc[df['NH3'].idxmax()].to_string())


if __name__ == "__main__":
    main()
