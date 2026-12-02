r"""Figures, tables and statistics of the paper, from the files written by run_experiments.py.

Usage:
    python make_plots.py                 reads results/
    python make_plots.py results_quick   reads another folder
It writes into the same folder:
    hyp.pdf, hypH.pdf       Figures 6 and 7 (|H| = 1 and |H| = 5; the file names used in imgs/ of the paper)
    hypothesis_stats.txt    the numbers quoted in the text about Figures 6 and 7 (D, its interval, AUC, ...)
    tables.tex              the rows of Tables 2, 4 and 5 (mean \pm standard deviation, in seconds); under Table 4,
                            as comment lines, the median and quartiles of the run times and of the speed-up per run
It needs no pyAgrum and works on partial results (a job that is still running or was killed): the tables use the
runs that are in the files and say how many there are.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no screen needed: the figures are only saved
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

sns.set_theme(style="whitegrid")
FIGURE_FILE = {1: "hyp.pdf", 5: "hypH.pdf"}


# ----------------------------------------------------------------------------------------------- Figures 6 and 7
def plot_hypothesis(df, title, path):
    """Left: cumulative distribution of the maximum JSD of relevant and irrelevant subsets; the largest vertical
    gap between the two curves is the KS statistic D. Right: share of relevant subsets per range of maximum JSD,
    with the number of subsets above each bar."""
    rel, irr = np.sort(df.max_jsd[df.relevant]), np.sort(df.max_jsd[~df.relevant])
    kinds = {True: f"relevant ({len(rel)})", False: f"irrelevant ({len(irr)})"}
    df = df.assign(kind=df.relevant.map(kinds))
    palette = {kinds[True]: "#e69f00", kinds[False]: "#440154"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    sns.ecdfplot(data=df, x="max_jsd", hue="kind", hue_order=[kinds[True], kinds[False]], palette=palette, ax=ax1)
    if len(rel) and len(irr):
        grid = np.sort(np.r_[rel, irr])
        f_rel = np.searchsorted(rel, grid, side="right") / len(rel)
        f_irr = np.searchsorted(irr, grid, side="right") / len(irr)
        k = np.argmax(np.abs(f_irr - f_rel))
        ax1.vlines(grid[k], f_rel[k], f_irr[k], colors="grey", linestyles="dashed")
        ax1.annotate(f"D = {abs(f_irr[k] - f_rel[k]):.2f}", (grid[k], (f_rel[k] + f_irr[k]) / 2),
                     xytext=(6, 0), textcoords="offset points", va="center", color="grey")
    ax1.set(xlabel="maximum JSD", ylabel="share of subsets with at most this JSD")
    if ax1.get_legend() is not None:
        ax1.get_legend().set_title(None)
    edges = [1e-9, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]
    labels = ["0", "(0, .01]", "(.01, .05]", "(.05, .1]", "(.1, .2]", "(.2, .3]", "(.3, .5]", "> .5"]
    df = df.assign(range=pd.Categorical(np.array(labels)[np.digitize(df.max_jsd, edges, right=True)], categories=labels),
                   share=df.relevant.astype(float))
    sns.barplot(data=df, x="range", y="share", order=labels, errorbar=None, color="#e69f00", saturation=1, ax=ax2)
    stats_per_range = df.groupby("range", observed=False).share.agg(["size", "mean"])
    for i, (n, share) in enumerate(stats_per_range.itertuples(index=False)):
        if n:
            ax2.text(i, share + 0.02, str(n), ha="center", fontsize=8)
    ax2.set(ylim=(0, 1.1), xlabel="maximum JSD", ylabel="share of relevant subsets")
    ax2.tick_params(axis="x", rotation=30)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def analyse_hypothesis(df, n_boot=2000, seed=0):
    """Statistics of the text, as in the notebook. The subsets of one scenario are not independent, so the only
    p-value is computed across scenarios: D with an interval from resampling whole scenarios, and one AUC per
    scenario tested against 0.5 with a Wilcoxon signed-rank test."""
    rng = np.random.default_rng(seed)
    groups = [(g.max_jsd[g.relevant].to_numpy(), g.max_jsd[~g.relevant].to_numpy()) for _, g in df.groupby("scenario")]
    rel, irr = np.concatenate([r for r, _ in groups]), np.concatenate([i for _, i in groups])
    lines = [f"{len(groups)} scenarios with subsets, {len(rel)} relevant and {len(irr)} irrelevant subsets"]
    if not (len(rel) and len(irr)):
        return lines + ["only one kind of subsets: no comparison"]
    D = stats.ks_2samp(rel, irr).statistic
    boot = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        r, i = np.concatenate([groups[k][0] for k in pick]), np.concatenate([groups[k][1] for k in pick])
        if len(r) and len(i):
            boot.append(stats.ks_2samp(r, i).statistic)
    auc = np.array([stats.mannwhitneyu(r, i).statistic / (len(r) * len(i)) for r, i in groups if len(r) and len(i)])
    lines += [f"KS statistic D = {D:.3f} (95% interval over scenarios {np.percentile(boot, 2.5):.3f} to {np.percentile(boot, 97.5):.3f})",
              f"median maximum JSD: relevant {np.median(rel):.3f}, irrelevant {np.median(irr):.3f}; "
              f"irrelevant subsets with maximum JSD above 0.1: {100 * np.mean(irr > 0.1):.1f}%"]
    if len(auc) >= 2 and np.any(auc != 0.5):
        lines.append(f"AUC > 0.5 in {(auc > 0.5).sum()} of {len(auc)} scenarios with both kinds of subsets, "
                     f"mean {auc.mean():.3f}; Wilcoxon signed-rank test p = {stats.wilcoxon(auc - 0.5).pvalue:.2g}")
    else:
        lines.append(f"only {len(auc)} scenarios with both kinds of subsets: no Wilcoxon test")
    for size, g in df.groupby("size"):
        if g.relevant.any() and (~g.relevant).any():
            lines.append(f"  size {size}: D = {stats.ks_2samp(g.max_jsd[g.relevant], g.max_jsd[~g.relevant]).statistic:.3f}")
    return lines


def figures(folder):
    files = sorted(folder.glob("hypothesis_H*.csv"), key=lambda p: int(p.stem.split("_H")[1]))
    text = []
    for path in files:
        hyp_size = int(path.stem.split("_H")[1])
        df = pd.read_csv(path)
        if df.empty:
            print(f"{path.name}: no subsets yet")
            continue
        df["relevant"] = df.relevant.astype(bool)
        figure = folder / FIGURE_FILE.get(hyp_size, f"hyp_H{hyp_size}.pdf")
        plot_hypothesis(df, f"|H| = {hyp_size}", figure)
        text += [f"|H| = {hyp_size} ({path.name}, figure {figure.name})"] + analyse_hypothesis(df) + [""]
    if text:
        (folder / "hypothesis_stats.txt").write_text("\n".join(text))
        print("\n".join(text))


# ----------------------------------------------------------------------------------------------- Tables 2, 4, 5
def cell(x):
    """mean \\pm standard deviation (the population one, np.std, as in the notebook), two decimals."""
    return f"{np.mean(x):.2f} \\pm {np.std(x):.2f}"


def size_gap(size_exh, size_heur):
    """100 (|O_exh| - |O_heur|) / |O_heur|, as in the notebook: 0 if the heuristic found a set at least as large as
    the exhaustive search, and 100 |O_exh| if it found none."""
    if size_exh <= size_heur:
        return 0.0
    if size_heur == 0:
        return 100.0 * size_exh
    return 100.0 * (size_exh / size_heur - 1)


def quartiles(x):
    """median [first quartile, third quartile]"""
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    return f"{q2:.2f} [{q1:.2f}, {q3:.2f}]"


def spread_table4(df):
    """Comment lines for the text about Table 4, whose standard deviations are as large as the means: median and
    quartiles of the run times, and of the speed-up of Algorithm 2 over brute force in each run."""
    lines = ["    % median [first quartile, third quartile] per |S|: run times in seconds, and speed-up BF/A2 per run"]
    for s, g in df.groupby("supp_size"):
        lines.append(f"    %   |S| = {s}: BF {quartiles(g.bf)}, A2 {quartiles(g.a2)}, speed-up {quartiles(g.bf / g.a2)}")
    return lines


def tabular(header, rows, runs_note):
    """Body of a booktabs table, to paste into the table environments of the paper."""
    lines = ["    \\toprule", "    " + " & ".join(header) + " \\\\", "    \\midrule"]
    lines += ["    " + " & ".join(r) + " \\\\" for r in rows]
    lines += ["    \\bottomrule"]
    return [f"    % {runs_note}"] + lines


def runs_note(df, by, name):
    """Number of runs per setting; a warning if they differ (a job that is still running or was killed)."""
    n = df.groupby(by).size()
    note = f"runs per {name}: " + ", ".join(f"{k}: {v}" for k, v in n.items())
    if n.nunique() > 1:
        print(f"WARNING: not all settings have the same number of runs ({note})")
    return note


def s_header(supp_sizes):
    return [f"{{$|\\varset{{S}}| = {s} $}}" for s in supp_sizes]


def tables(folder):
    out = []
    path = folder / "table2_runs.csv"
    if path.exists() and not (df := pd.read_csv(path)).empty:
        supp = sorted(df.supp_size.unique())
        rows = []
        for k, g in df.groupby("hyp_size"):
            for i, (col, alg) in enumerate([("bf", "BF"), ("a1", "A1")]):
                rows.append([f"$|\\varset{{H}}| = {k} $" if i == 0 else "", alg] +
                            [cell(g[g.supp_size == s][col]) if (g.supp_size == s).any() else "" for s in supp])
        if not df.agree.astype(bool).all():
            print(f"WARNING table2: BF and A1 found different relevant singletons in {(~df.agree.astype(bool)).sum()} runs")
        out += ["% Table 2 (tab:exp.singletons)"] + tabular(["{}", "Alg"] + s_header(supp), rows,
                                                           runs_note(df, ["hyp_size", "supp_size"], "(|H|, |S|)")) + [""]
    path = folder / "table4_runs.csv"
    if path.exists() and not (df := pd.read_csv(path)).empty:
        supp = sorted(df.supp_size.unique())
        rows = [[label] + [cell(df[df.supp_size == s][col]) for s in supp]
                for col, label in [("bf", "Brute force"), ("a2", "Exhaustive (prunings)")]]
        out += ["% Table 4 (tab:exp.exhautive)"] + tabular(["{}"] + s_header(supp), rows,
                                                          runs_note(df, "supp_size", "|S|")) + spread_table4(df) + [""]
    path = folder / "table5_runs.csv"
    if path.exists() and not (df := pd.read_csv(path)).empty:
        df["gap_jsd"] = [size_gap(a, b) for a, b in zip(df.size_a2, df.size_jsd)]
        df["gap_mb"] = [size_gap(a, b) for a, b in zip(df.size_a2, df.size_mb)]
        supp = sorted(df.supp_size.unique())
        rows = [[label] + [cell(df[df.supp_size == s][col]) for s in supp]
                for col, label in [("a2", "Exhaustive (pruning)"), ("hc_jsd", "Hill climbing JSD"),
                                   ("gap_jsd", "Size gap JSD (\\%)"), ("hc_mb", "Hill climbing MB"),
                                   ("gap_mb", "Size gap MB (\\%)")]]
        out += ["% Table 5 (tab:exp.heuristic); the paper shows |S| = 2, 6, 10"] + tabular(
            ["{}"] + s_header(supp), rows, runs_note(df, "supp_size", "|S|")) + [""]
    if out:
        (folder / "tables.tex").write_text("\n".join(out))
        print("\n".join(out))


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
    if not folder.is_dir():
        sys.exit(f"{folder} does not exist: run run_experiments.py first")
    figures(folder)
    tables(folder)
    print(f"written in {folder}")
