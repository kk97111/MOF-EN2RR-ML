"""
Render the SI figures/tables of the ML section into outputs/si/:

  Figure S7  closed-loop workflow
  Figure S8  tunable design space (6,016-candidate grid)
  Table S2   design variables, levels and bounds
  Table S3   iteration-by-iteration best model and relative improvement,
             read from outputs/table_s3.csv (run benchmark_iterations.py first)
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Circle
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs", "si")
os.makedirs(OUT, exist_ok=True)

DPI = 200
BLUE = "#DAE8FC"
BLUE_E = "#6C8EBF"
GREEN = "#D5E8D4"
GREEN_E = "#82B366"
YELLOW = "#FFF2CC"
YELLOW_E = "#D6B656"


def _save(fig, name, size):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    im = Image.open(path)
    if im.size != size:
        im.resize(size, Image.LANCZOS).save(path)
    print(f"{name}: {Image.open(path).size} (target {size})")
    return path


def _box(ax, cx, cy, w, h, text, fc, ec, fs=11):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="square,pad=0", linewidth=1.6,
                                facecolor=fc, edgecolor=ec))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3)


def _arrow(ax, p0, p1, color="black", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=18,
                                 linewidth=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def figure_s7(size=(1824, 1484)):
    fig, ax = plt.subplots(figsize=(size[0] / DPI, size[1] / DPI))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.add_patch(Circle((16, 96), 2.4, facecolor="black", edgecolor="#CC0000", linewidth=2.0))
    _box(ax, 16, 83, 30, 11, "Database construction\n(initial 49-MOF\ncomposition survey)", BLUE, BLUE_E)
    _box(ax, 16, 63, 30, 11, "Training database\n(cumulative pools,\n16 $\\rightarrow$ 78 MOFs)", GREEN, GREEN_E)
    _box(ax, 52, 63, 28, 11, "ML model training &\ncandidate ranking\n(dual-objective fitness)", BLUE, BLUE_E)
    _box(ax, 85, 63, 26, 11, "DFT sanity screen\nand expert selection", BLUE, BLUE_E)
    _box(ax, 85, 33, 26, 9, "Synthesis", BLUE, BLUE_E)

    ax.add_patch(Polygon([(16, 39), (31, 33), (16, 27), (1, 33)], closed=True,
                         facecolor=YELLOW, edgecolor="#CC0000", linewidth=1.8))
    ax.text(16, 33, "Evaluation", ha="center", va="center", fontsize=11, zorder=3)
    ax.add_patch(Circle((16, 6), 2.9, facecolor="none", edgecolor="#CC0000", linewidth=2.0))
    ax.add_patch(Circle((16, 6), 2.0, facecolor="black", edgecolor="none"))

    _arrow(ax, (16, 93.6), (16, 88.5), "#CC0000")
    _arrow(ax, (16, 77.5), (16, 68.5), "black")
    _arrow(ax, (31, 63), (38, 63), "black")
    _arrow(ax, (66, 63), (72, 63), "black")
    _arrow(ax, (85, 57.5), (85, 37.5), "black")
    _arrow(ax, (72, 33), (31.5, 33), "black")
    _arrow(ax, (16, 39), (16, 57.5), "#CC0000")
    _arrow(ax, (16, 27), (16, 9.0), "#CC0000")

    ax.text(18.5, 48.5, "New samples considerably\nimprove ML model metrics",
            ha="left", va="center", fontsize=10)
    ax.text(18.5, 17.5, "New samples do not considerably\nimprove ML model metrics",
            ha="left", va="center", fontsize=10)

    fig.subplots_adjust(0, 0, 1, 1)
    return _save(fig, "figS7_workflow.png", size)


def figure_s8(size=(2564, 2368)):
    fig, ax = plt.subplots(figsize=(size[0] / DPI, size[1] / DPI))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def rbox(x0, y0, w, h):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.6,rounding_size=2.2",
                                    linewidth=1.8, facecolor="white", edgecolor="black"))

    rbox(1, 78, 46, 20)
    ax.text(24, 95.5, "Node metal substitution over Cr", ha="center", va="center",
            fontsize=14, fontweight="bold")
    metals = ["Al$^{3+}$", "Fe$^{3+}$", "Mg$^{2+}$", "Sn$^{4+}$", "Co$^{2+}$"]
    for i, m in enumerate(metals):
        ax.text(6, 91.5 - 2.9 * i, f"$\\bullet$  {m} at levels: 5%, 10%, 15%",
                ha="left", va="center", fontsize=12.5)

    rbox(53, 78, 46, 20)
    ax.text(76, 95.5, "Linker functionalization (BDC-R)", ha="center", va="center",
            fontsize=14, fontweight="bold")
    groups = ["NH$_2$", "OH", "(OH)$_2$", "Br", "NO$_2$"]
    for i, g in enumerate(groups):
        ax.text(58, 91.5 - 2.9 * i, f"$\\bullet$  R = {g} at loadings: 5%, 10%, 15%",
                ha="left", va="center", fontsize=12.5)

    ax.text(24, 74.5, "Choose up to 3 secondary metals per node",
            ha="center", va="center", fontsize=12)
    ax.text(76, 74.5, "Select 0 or 1 group per design",
            ha="center", va="center", fontsize=12)

    x0, y0, cw, ch = 12, 34, 17.2, 6.6
    for j, g in enumerate(groups):
        ax.text(x0 + cw * (j + 0.5), y0 + 5 * ch + 2.4, g, ha="center", va="center", fontsize=14)
    for i, m in enumerate(metals):
        ax.text(x0 - 2.6, y0 + ch * (4.5 - i), m, ha="right", va="center", fontsize=14)
        for j, g in enumerate(groups):
            ax.add_patch(FancyBboxPatch((x0 + cw * j, y0 + ch * (4 - i)), cw, ch,
                                        boxstyle="square,pad=0", linewidth=1.2,
                                        facecolor="white", edgecolor="black"))
            ax.text(x0 + cw * (j + 0.5), y0 + ch * (4.5 - i),
                    f"{m.split('$')[0]} $\\times$ {g}", ha="center", va="center", fontsize=13)

    rbox(1, 3, 98, 24)
    ax.text(50, 24.5, "Constraints and accounting", ha="center", va="center",
            fontsize=14, fontweight="bold")
    ax.text(50, 20.8, "Example recipe: Fe$_5$Al$_{10}$Cr$_{85}$ (node), OH$_{15}$ (linker) "
                      "$\\rightarrow$ 1 candidate", ha="center", va="center", fontsize=13)
    lines = [
        "Discrete levels: 5%, 10%, 15% per selected metal and linker group",
        "Node composition uses Cr as the balance metal; H$_2$BDC balances the linker content",
        "Up to 3 secondary metals per node (376 node configurations)",
        "0 or 1 linker group per design (16 linker configurations)",
        "Enumerated grid: 376 $\\times$ 16 = 6,016 candidates; synthesized to date: 78",
    ]
    for i, t in enumerate(lines):
        ax.text(8, 17.0 - 2.9 * i, f"$\\bullet$  {t}", ha="left", va="center", fontsize=12.5)

    fig.subplots_adjust(0, 0, 1, 1)
    return _save(fig, "figS8_design_space.png", size)


def table_s2(size=(2403, 443)):
    rows = [
        ["Node metals", "{Fe, Al, Mg, Sn, Co}", "choose up to 3 metals per node", "-", "5"],
        ["Node metal fraction(s)", "{5, 10, 15} each; remainder Cr", "discrete", "% of node metals", "376 node configs"],
        ["Linker group R", "{Br, OH, (OH)2, NH2, NO2}", "choose 0 or 1 group", "-", "5"],
        ["Linker R fraction", "{5, 10, 15} of total linkers; remainder H2BDC", "discrete", "% of linkers", "16 linker configs"],
        ["Total screened grid", "node configs x linker configs", "-", "-", "6,016"],
    ]
    header = ["Factor", "Levels / allowed values", "Increment / options", "Unit", "Count"]

    fig, ax = plt.subplots(figsize=(size[0] / DPI, size[1] / DPI))
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=header, loc="center",
                   colWidths=[0.18, 0.30, 0.22, 0.15, 0.15], cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.35)
    for (r, _), cell in tab.get_celld().items():
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(fontweight="bold")
    fig.subplots_adjust(0.005, 0.02, 0.995, 0.98)
    return _save(fig, "tableS2_design_variables.png", size)


def table_s3(size=(2003, 923)):
    """Draw SI Table S3 from the benchmark output (five repeated 5-fold CV)."""
    src = os.path.join(HERE, "outputs", "table_s3.csv")
    df = pd.read_csv(src)
    header = ["Target", "Transition", "Best model", "CV R2 (rho)", "CV R2 s.d.",
              "Relative improvement (%)"]
    rows = [[row["target"], row["transition"].replace("->", " -> "), row["best_model"],
             f"{row['R2']:.3f} ({row['rho']:.3f})", f"{row['R2_std']:.3f}",
             f"{row['dR2_%']:+.1f} / {row['drho_%']:+.1f}"]
            for _, row in df.iterrows()]

    fig, ax = plt.subplots(figsize=(size[0] / DPI, size[1] / DPI))
    ax.axis("off")
    tab = ax.table(cellText=rows, colLabels=header, loc="center",
                   colWidths=[0.11, 0.14, 0.19, 0.20, 0.13, 0.23], cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.28)
    for (r, _), cell in tab.get_celld().items():
        cell.set_linewidth(0.8)
        if r == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(fontweight="bold")
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.98)
    return _save(fig, "tableS3_iteration_metrics.png", size)


if __name__ == "__main__":
    figure_s7()
    figure_s8()
    table_s2()
    table_s3()
    print(f"\nwrote figures to {OUT}")
