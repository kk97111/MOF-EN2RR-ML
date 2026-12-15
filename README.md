# Active-learning-guided design of MOFs for electrochemical N₂ reduction

Code and data for the machine-learning part of the study: an active-learning
(AL)-guided workflow that designs multi-metal, linker-functionalized
MIL-101(Cr) MOFs for the electrochemical nitrogen reduction reaction (EN₂RR).

The repository reproduces the ML results in the paper:

| Paper item | Script | Output |
|---|---|---|
| Figure 2 (CV R² across nine cumulative iterations) | `benchmark_iterations.py` | `outputs/fig2_evolution.png`, `outputs/iteration_metrics.csv` |
| Figure 3 (relative improvement between iterations) | `benchmark_iterations.py` | `outputs/fig3_relative.png`, `outputs/table_s3.csv` |
| SI Table S3 (best model per transition) | `make_si_figures.py` | `outputs/si/tableS3_iteration_metrics.png` |
| SI Table S2 / Figure S8 (6,016-candidate design grid) | `screen_space.py`, `make_si_figures.py` | `outputs/screen_ranked.csv`, `outputs/si/` |
| SI Figures S9 / S10 (SHAP importance) | `shap_analysis.py` | `outputs/fig_shap_*_designvars.png`, `outputs/shap_importance.csv` |
| SI Figure S7 (workflow) | `make_si_figures.py` | `outputs/si/figS7_workflow.png` |
| Acquisition function (UCB) and retrospective AL replay | `active_learning.py` | `outputs/al_replay.csv`, `outputs/fig_al_replay.png` |

## Data

| File | Content |
|---|---|
| `data/performance.csv` | 78 experimentally tested MOFs: `sample`, NH₃ yield (μg h⁻¹ mg⁻¹), FE (%) and `iteration` |
| `data/compositions.py` | 12 composition features per sample (%), from SI Tables S1 and S4 |
| `data/dataset.csv` | The two joined on sample number (written by `build_dataset.py`) |

Features: node metals `Cr, Fe, Al, Mg, Sn, Co` (sum to 100) and linkers
`H2BDC, Br, OH, OH2, NH2, NO2` (sum to 100; `OH2` = (OH)₂-H₂BDC).
Sample 89 is kept exactly as reported in SI Table S4 (metals sum to 103 %);
`build_dataset.py` reports it in its validation check.

`iteration` 0 is the pristine MIL-101(Cr) baseline, iterations 1–4 are the
initial composition survey (49 MOFs including the baseline), and iterations
5–9 are the five ML-guided synthesis batches (samples 63–91). Models at
iteration *k* are trained on all samples up to and including iteration *k*,
giving cumulative pools of 16, 25, 34, 49, 55, 61, 66, 70 and 78 samples.

## Methods in brief

- **Models**: Random Forest, Decision Tree, SVM (RBF), MLP and XGBoost
  (`ml_utils.py`), all with a fixed seed (42).
- **Evaluation**: five repeated 5-fold cross-validation splits per pool;
  R² and Pearson ρ are means over repeats, s.d. is the spread of R² across
  repeats. Train R² is also recorded to show optimism.
- **Fitness**: J = 0.1·FE + 0.9·NH₃.
- **Acquisition**: UCB, α(x) = μ(x) + λσ(x) with λ = 0.1, where σ comes from a
  10-member bootstrap XGBoost ensemble.
- **Design space**: up to three of Fe/Al/Mg/Sn/Co at 5/10/15 % on the Cr node
  (376 configurations) × zero or one of Br/OH/(OH)₂/NH₂/NO₂ at 5/10/15 % of the
  linker (16 configurations) = 6,016 candidates.
- **Interpretability**: XGBoost native TreeSHAP (`pred_contribs=True`). The
  balance terms Cr and H₂BDC are dropped for the design-variable variant used
  in the SI, since they are fixed by the other columns.

## Key results

| Target | Best final model | CV R² (mean ± s.d.) | ρ |
|---|---|---|---|
| FE | Random Forest | 0.850 ± 0.013 | 0.922 |
| NH₃ yield | Random Forest | 0.938 ± 0.004 | 0.969 |

XGBoost reaches CV R² 0.801 (FE) and 0.870 (NH₃) with the highest final rank
correlation (ρ = 0.935 and 0.972) and is used as the surrogate for ranking
and SHAP analysis. The per-transition results are in `outputs/table_s3.csv`.

## Running

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

The full pipeline takes about 2–3 minutes on a CPU. Each step can also be run on
its own (`python benchmark_iterations.py`, etc.) after `build_dataset.py`.

### Reproducibility note

All randomness is seeded, and SVM, MLP and the dataset reproduce exactly. The
tree-based models (Random Forest, Decision Tree, XGBoost) can shift in the
third decimal place with different library versions; for example, the final FE
Random Forest CV R² is 0.850 in the committed outputs and 0.848 with the
versions pinned in `requirements.txt`. Best models, rankings and conclusions
are unchanged. The files in `outputs/` are the ones reported in the paper.

## Repository layout

```
├── run_all.py                # runs every step in order
├── build_dataset.py          # join compositions + performance -> data/dataset.csv
├── ml_utils.py               # features, model definitions, metrics, repeated CV
├── benchmark_iterations.py   # Figures 2-3, Table S3 data
├── active_learning.py        # UCB acquisition, retrospective AL replay
├── screen_space.py           # 6,016-candidate grid screening
├── shap_analysis.py          # SHAP importance (Figures S9-S10)
├── make_si_figures.py        # renders SI Figures S7-S8, Tables S2-S3
├── data/
└── outputs/
```
