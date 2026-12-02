"""Experiments of the paper "MAP-independence" (IJAR, revised version), as a script for a remote server.

The same experiments as the "Paper experiments" part of Experiments.ipynb, without plots. Each experiment writes
its raw numbers to CSV files in results/, one row per run, written as soon as the run ends: a job that is killed
keeps what it has done. make_plots.py reads these files and makes the figures, the LaTeX tables and the statistics.

Usage, from any folder (paths are relative to this file):
    python run_experiments.py                        all experiments, in the order of the paper
    python run_experiments.py table2 table5          only some of them
    python run_experiments.py --quick                small sizes, to check that everything runs (results_quick/)
    nohup python run_experiments.py > run.log 2>&1 &     on the server: keeps running after you log out
If a results file already exists, the script stops before running anything: --resume skips the runs that are
already in the files (to continue a job that was killed), --overwrite starts again.

Experiment   Paper                                    Files in results/
fig67        Figures 6 and 7 (relevance and JSD)      hypothesis_H1.csv, hypothesis_H5.csv
table2       Table 2 (singletons, Andes)              table2_runs.csv
table4       Table 4 (BF vs Algorithm 2, Insurance)   table4_runs.csv
table5       Table 5 (Algorithm 2 vs Algorithm 4)     table5_runs.csv
hepatitis    Tables 1 and 6 (Hepatitis example)       hepatitis.txt, hepatitis_patients.tex,
                                                      hepatitis_map_per_record.csv, hepatitis.bifxml

Randomness: each run has its own random generator, seeded with (SEED, experiment, sizes, run), so every run is
reproducible on its own and --resume gives the same runs as an uninterrupted job. The draws differ from those of
the notebook, which used one random sequence for everything.
"""
import argparse
import csv
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyAgrum as gum
from sklearn.experimental import enable_iterative_imputer  # noqa: F401 (needed for impute.IterativeImputer)
from sklearn import impute

from defeater_explanations.approximate_algorithms import hill_climbing, hill_climbing_mb
from defeater_explanations.exact_algorithms import get_defeaters_brute_force, get_defeaters_pgm, hypothesis
from defeater_explanations.map_independence import map_independence
from defeater_explanations.utils import list_diff, map_query, potential_to_array

ROOT = Path(__file__).resolve().parent
SEED = 42

# Sizes of the paper, and small ones for --quick
FULL = {
    "fig67": dict(hyp_sizes=[1, 5], supp_size=6, scenarios=100),
    "table2": dict(hyp_sizes=[1, 5, 10], supp_sizes=[50, 100, 150, 200], runs=10),
    "table4": dict(supp_sizes=[2, 4, 6, 8], runs=10),
    "table5": dict(supp_sizes=[2, 6, 10, 14], runs=10),  # 5 in the 2023 notebook; the paper now says 10
}
QUICK = {
    "fig67": dict(hyp_sizes=[1, 5], supp_size=6, scenarios=5),
    "table2": dict(hyp_sizes=[1, 5], supp_sizes=[20], runs=2),
    "table4": dict(supp_sizes=[2, 4], runs=2),
    "table5": dict(supp_sizes=[2, 4], runs=2),
}
OUTPUTS = {
    "fig67": ["hypothesis_H{}.csv"],  # one file per size of H
    "table2": ["table2_runs.csv"],
    "table4": ["table4_runs.csv"],
    "table5": ["table5_runs.csv"],
    "hepatitis": ["hepatitis.txt", "hepatitis_patients.tex", "hepatitis_map_per_record.csv", "hepatitis.bifxml"],
}
EXPERIMENT_ID = {"fig67": 67, "table2": 2, "table4": 4, "table5": 5}

log = logging.getLogger("experiments")


# ----------------------------------------------------------------------------------------------- helpers
def rng_for(experiment, *key):
    """Random generator of one run: depends only on SEED, the experiment and the key (sizes, run)."""
    return np.random.default_rng([SEED, EXPERIMENT_ID[experiment], *key])


def split_nodes(columns, rng, n_supp, n_hyp=None, hyp=None):
    """Random split of the nodes of a record into H, S and E: H is given (hyp) or made of the first n_hyp nodes of
    a random order; S is made of the next n_supp nodes; the other nodes are the evidence E."""
    order = [str(c) for c in rng.permutation([c for c in columns if hyp is None or c not in hyp])]
    if hyp is None:
        hyp, order = order[:n_hyp], order[n_hyp:]
    return list(hyp), order[:n_supp], order[n_supp:]


def timed(f, *args, **kwargs):
    """Run f and return (seconds, result)."""
    t0 = time.perf_counter()
    result = f(*args, **kwargs)
    return time.perf_counter() - t0, result


def largest(sets):
    """Size of the largest set in a list of sets (0 if the list is empty)."""
    return max((len(s) for s in sets), default=0)


class RunFile:
    """CSV file with one row per run (or per subset, for fig67), appended and flushed as soon as the run ends.
    With resume=True, the keys already in the file are remembered, so that those runs can be skipped."""

    def __init__(self, path, columns, key, resume):
        self.path, self.columns, self.key = path, columns, key
        self.done = set()
        if resume and path.exists():
            old = pd.read_csv(path)
            self.done = {tuple(row) for row in old[key].itertuples(index=False)}
        if not self.done:
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(columns)

    def skip(self, *key):
        return tuple(key) in self.done

    def add(self, *rows):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerows([[row[c] for c in self.columns] for row in rows])


def draw_records(bif, n):
    """n records sampled from a network (always the same ones: pyAgrum's generator is seeded first)."""
    bn = gum.loadBN(str(ROOT / "bifs" / bif))
    gum.initRandom(SEED)
    gen = gum.BNDatabaseGenerator(bn)
    gen.drawSamples(n)
    return bn, gen.to_pandas()


# ----------------------------------------------------------------------------------------------- experiments
def fig67(out, cfg, resume):
    """Figures 6 and 7: for each scenario (a record of Insurance, a random H, a random S of 6 nodes, the other
    nodes observed), whether each subset R of S is relevant and its maximum JSD. Nodes d-separated from H given E
    are left out by hypothesis(). One row per subset."""
    bn, data = draw_records("insurance.bif", cfg["scenarios"])
    for hyp_size in cfg["hyp_sizes"]:
        runs = RunFile(out / f"hypothesis_H{hyp_size}.csv",
                       ["scenario", "hyp", "supp", "size", "relevant", "max_jsd"], ["scenario"], resume)
        t_start = time.perf_counter()
        for s in range(cfg["scenarios"]):
            if runs.skip(s):
                continue
            hyp, supp, ev_nodes = split_nodes(data.columns, rng_for("fig67", hyp_size, s), cfg["supp_size"], n_hyp=hyp_size)
            ev = {v: data.iloc[s][v] for v in ev_nodes}
            res, _ = hypothesis(bn, ev, hyp)
            runs.add(*[dict(scenario=s, hyp="|".join(hyp), supp="|".join(supp), size=size, relevant=rel, max_jsd=jsd)
                       for rel, jsd, size in res])
            log.info(f"fig67 |H|={hyp_size} scenario {s + 1}/{cfg['scenarios']}: {len(res)} subsets "
                     f"({time.perf_counter() - t_start:.0f} s so far)")


def table2(out, cfg, resume):
    """Table 2: relevant singletons on Andes. Random H (1, 5 or 10 nodes) and S (50 to 200 nodes); the other nodes
    are observed with the values of record `run`. Times of brute force (BF) and of Algorithm 1 (A1), which always
    uses the competitor bound. `agree` checks that both find the same relevant singletons."""
    bn, data = draw_records("andes.bif", 20)
    runs = RunFile(out / "table2_runs.csv", ["hyp_size", "supp_size", "run", "bf", "a1", "agree"],
                   ["hyp_size", "supp_size", "run"], resume)
    for k in cfg["hyp_sizes"]:
        for j in cfg["supp_sizes"]:
            for run in range(cfg["runs"]):
                if runs.skip(k, j, run):
                    continue
                hyp, supp, ev_nodes = split_nodes(data.columns, rng_for("table2", k, j, run), j, n_hyp=k)
                ev = {v: data.iloc[run][v] for v in ev_nodes}
                t_bf, (rel_bf, _) = timed(get_defeaters_brute_force, bn, ev, hyp, depth=1)
                t_a1, (rel_a1, _) = timed(get_defeaters_pgm, bn, ev, hyp, depth=1, evaluate_singletons=True,
                                          competitor_bound=True)
                agree = set(rel_bf) == set(rel_a1)
                runs.add(dict(hyp_size=k, supp_size=j, run=run, bf=t_bf, a1=t_a1, agree=agree))
                log.info(f"table2 |H|={k} |S|={j} run {run}: BF {t_bf:.2f} s, A1 {t_a1:.2f} s"
                         f"{'' if agree else '  RESULTS DIFFER'}")


def table4(out, cfg, resume):
    """Table 4: H = {Accident} on Insurance, random S; the other nodes are observed with the values of record
    `run`. Times of brute force and of Algorithm 2 (singletons checked directly)."""
    bn, data = draw_records("insurance.bif", 20)
    runs = RunFile(out / "table4_runs.csv", ["supp_size", "run", "bf", "a2"], ["supp_size", "run"], resume)
    for j in cfg["supp_sizes"]:
        for run in range(cfg["runs"]):
            if runs.skip(j, run):
                continue
            hyp, supp, ev_nodes = split_nodes(data.columns, rng_for("table4", j, run), j, hyp=["Accident"])
            ev = {v: data.iloc[run][v] for v in ev_nodes}
            t_bf, _ = timed(get_defeaters_brute_force, bn, ev, hyp)
            t_a2, _ = timed(get_defeaters_pgm, bn, ev, hyp)
            runs.add(dict(supp_size=j, run=run, bf=t_bf, a2=t_a2))
            log.info(f"table4 |S|={j} run {run}: BF {t_bf:.2f} s, A2 {t_a2:.2f} s")


def table5(out, cfg, resume):
    """Table 5: same setting as Table 4. Times of Algorithm 2 and of the two heuristics of Algorithm 4 (candidates
    ordered by JSD, and Markov blanket first), and the size of the largest irrelevant set found by each. The size
    gap is computed from these sizes by make_plots.py."""
    bn, data = draw_records("insurance.bif", 20)
    runs = RunFile(out / "table5_runs.csv",
                   ["supp_size", "run", "a2", "hc_jsd", "hc_mb", "size_a2", "size_jsd", "size_mb"],
                   ["supp_size", "run"], resume)
    for j in cfg["supp_sizes"]:
        for run in range(cfg["runs"]):
            if runs.skip(j, run):
                continue
            hyp, supp, ev_nodes = split_nodes(data.columns, rng_for("table5", j, run), j, hyp=["Accident"])
            ev = {v: data.iloc[run][v] for v in ev_nodes}
            t_a2, (_, irr_a2) = timed(get_defeaters_pgm, bn, ev, hyp, evaluate_singletons=False)
            t_jsd, irr_jsd = timed(hill_climbing, bn, ev, hyp)
            t_mb, irr_mb = timed(hill_climbing_mb, bn, ev, hyp)
            runs.add(dict(supp_size=j, run=run, a2=t_a2, hc_jsd=t_jsd, hc_mb=t_mb,
                          size_a2=largest(irr_a2), size_jsd=len(irr_jsd), size_mb=len(irr_mb)))
            log.info(f"table5 |S|={j} run {run}: A2 {t_a2:.2f} s, HC JSD {t_jsd:.2f} s, HC MB {t_mb:.2f} s; "
                     f"largest irrelevant set {largest(irr_a2)} / {len(irr_jsd)} / {len(irr_mb)}")


def hepatitis(out, cfg, resume):
    """Hepatitis example: pre-processing, learning the network (Table 1), the two patients of Table 6 and their
    relevant and irrelevant sets of blood tests, as in the notebook."""
    med_data = pd.read_csv(ROOT / "datasets" / "hepatitis.csv")

    # Impute the numerical attributes (iterative imputation started from the means), then the others (most
    # frequent value)
    num_columns = ["age", "bilirubin", "alk_phosphate", "sgot", "albumin", "protime"]
    int_columns = ["age", "alk_phosphate", "sgot", "protime"]
    imputed = impute.IterativeImputer(missing_values=np.nan, initial_strategy="mean").fit_transform(med_data[num_columns])
    for i, name in enumerate(num_columns):
        med_data[name] = imputed[:, i]
    med_data = pd.DataFrame(impute.SimpleImputer(missing_values=np.nan, strategy="most_frequent").fit_transform(med_data),
                            columns=med_data.columns)
    for i in list_diff(num_columns, int_columns):
        med_data = med_data.astype({i: "float64"})
    for i in int_columns:
        med_data = med_data.astype({i: "int64"})

    # Binning: three equal-frequency bins for bilirubin, alk_phosphate, sgot and albumin; intervals of 20 years for
    # age and of width 25 for protime
    for i in num_columns[1:5]:
        med_data[i] = pd.qcut(med_data[i], q=3)
    med_data["age"] = pd.cut(med_data["age"], bins=list(range(0, 90, 20)))
    med_data["protime"] = pd.cut(med_data["protime"], bins=list(range(0, 110, 25)), include_lowest=True)
    for i in num_columns:
        med_data = med_data.astype({i: "str"})

    learner = gum.BNLearner(med_data)
    bn_med = learner.useGreedyHillClimbing().useScoreK2().learnBN()

    difficult = ["bilirubin", "alk_phosphate", "sgot", "albumin", "protime"]
    target = ["class"]
    labels = bn_med.variableFromName("class").labels()

    def posterior(ev):
        return potential_to_array(map_query(bn_med, ev, target), target).ravel()

    def patient(record):
        return {c: v for c, v in med_data.iloc[record].items() if c not in difficult + target}

    patients = {"Patient 1": patient(154), "Patient 2": patient(136)}  # records 155 and 137 of the dataset
    patient_3 = {c: v for c, v in patients["Patient 2"].items()
                 if c not in ["liver_big", "liver_firm", "spleen_palpable", "steroid"]}

    lines = [f"Learned network: {bn_med.size()} nodes, {bn_med.sizeArcs()} arcs (Table 1)", ""]
    for name, ev in patients.items():
        relevant_sets, irrelevant_sets = get_defeaters_pgm(bn_med, ev, target, evaluate_singletons=False)
        p = posterior(ev)
        lines += [f"{name}: {ev}",
                  "  Pr(class | e): " + ", ".join(f"{l} {q:.3f}" for l, q in zip(labels, p)) + f"  -> MAP {labels[p.argmax()]}",
                  f"  minimal relevant sets: {relevant_sets}",
                  f"  maximal irrelevant sets: {irrelevant_sets}", ""]
    lines += [f"Patient 1, the five tests together irrelevant: {map_independence(bn_med, difficult, patients['Patient 1'], target)}",
              f"Patient 2, {{sgot, albumin, alk_phosphate, protime}} irrelevant: "
              f"{map_independence(bn_med, ['sgot', 'albumin', 'alk_phosphate', 'protime'], patients['Patient 2'], target)}",
              f"Patient 2 without liver_big, liver_firm, spleen_palpable and steroid ('patient 3'): {patient_3}",
              f"  {{sgot, albumin, alk_phosphate}} irrelevant: "
              f"{map_independence(bn_med, ['sgot', 'albumin', 'alk_phosphate'], patient_3, target)}"]
    (out / "hepatitis.txt").write_text("\n".join(lines) + "\n")
    log.info("hepatitis:\n" + "\n".join(lines))

    (out / "hepatitis_patients.tex").write_text(pd.DataFrame(list(patients.values()), index=list(patients)).to_latex())

    # Most likely class of every record when the five tests are not observed (used to choose the patients)
    rows = []
    for n in range(len(med_data)):
        p = posterior(patient(n))
        rows.append(dict(record=n, class_in_data=med_data.iloc[n]["class"], map_class=labels[p.argmax()], pr_map=p.max()))
    pd.DataFrame(rows).to_csv(out / "hepatitis_map_per_record.csv", index=False)

    try:
        gum.saveBN(bn_med, str(out / "hepatitis.bifxml"))
    except Exception as e:  # the results above do not depend on it
        log.warning(f"could not save the learned network: {e}")


EXPERIMENTS = {"fig67": fig67, "table2": table2, "table4": table4, "table5": table5, "hepatitis": hepatitis}


# ----------------------------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", help=f"experiments to run, among {', '.join(EXPERIMENTS)} (default: all)")
    parser.add_argument("--quick", action="store_true", help="small sizes, to check that everything runs")
    parser.add_argument("--out", type=Path, help="folder for the results (default: results/, or results_quick/)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help="skip the runs already in the results files")
    group.add_argument("--overwrite", action="store_true", help="replace existing results files")
    args = parser.parse_args()

    unknown = set(args.experiments) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments {sorted(unknown)}; choose among {list(EXPERIMENTS)}")
    selected = [e for e in EXPERIMENTS if e in (args.experiments or EXPERIMENTS)]  # always in the paper's order
    sizes = QUICK if args.quick else FULL
    out = args.out or ROOT / ("results_quick" if args.quick else "results")
    out.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "run.log")])

    # Check the results files of all selected experiments before running anything
    existing = [out / f.format(h) for e in selected for f in OUTPUTS[e]
                for h in (sizes["fig67"]["hyp_sizes"] if "{}" in f else [None]) if (out / f.format(h)).exists()]
    if existing and not (args.resume or args.overwrite):
        sys.exit("These results files exist already: " + ", ".join(p.name for p in existing) +
                 "\nUse --resume to continue them or --overwrite to start again.")

    log.info(f"experiments {selected}, results in {out}, pyAgrum {gum.__version__}")
    for e in selected:
        if e == "hepatitis" and args.resume and (out / "hepatitis.txt").exists():
            log.info("hepatitis: already done, skipped")
            continue
        t0 = time.perf_counter()
        log.info(f"===== {e}")
        EXPERIMENTS[e](out, sizes.get(e), args.resume)
        log.info(f"===== {e} done in {time.perf_counter() - t0:.0f} s")
    log.info("all done; now run: python make_plots.py " + str(out))


if __name__ == "__main__":
    main()
