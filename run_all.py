"""Run the full ML pipeline end to end."""
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
STEPS = [
    ("Build dataset (compositions + performance)", "build_dataset.py"),
    ("Iteration benchmark (Fig 2/3, Table S3)", "benchmark_iterations.py"),
    ("Active-learning replay (acquisition/UCB)", "active_learning.py"),
    ("Design-space screening (Table S2)", "screen_space.py"),
    ("SHAP interpretability (Fig S9/S10)", "shap_analysis.py"),
    ("SI figures and tables (Fig S7/S8, Table S2/S3)", "make_si_figures.py"),
]

for i, (desc, script) in enumerate(STEPS, 1):
    print(f"\n{'='*70}\n[{i}/{len(STEPS)}] {desc}\n{'='*70}")
    r = subprocess.run([sys.executable, os.path.join(HERE, script)])
    if r.returncode != 0:
        print(f"step failed: {script}")
        sys.exit(r.returncode)
print("\nAll steps complete. See outputs/.")
