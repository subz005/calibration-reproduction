"""Turn cached logits into metrics, figures and a report. No training happens here.

    python -m src.experiments 1        # one experiment
    python -m src.experiments all      # all six, then refresh results/REPORT.md and the README
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from src import plots, report
from src.calibrate import METHODS, Temperature, Uncalibrated
from src.metrics import N_BINS, evaluate, reliability_bins

LABELS = {
    "uncalibrated": "Uncalibrated", "temperature": "Temperature scaling", "vector": "Vector scaling",
    "histogram": "Histogram binning (equal width)",
    "histogram_equal_size": "Histogram binning (equal size, added later)", "isotonic": "Isotonic regression",
}
# Guo et al., table 1: ECE (%) with 15 bins for ResNet-110. Shown next to our numbers, never mixed in.
# The paper has one histogram binning result and does not say which kind of bins it used.
PAPER_ECE = {
    "CIFAR-100": {"uncalibrated": 16.53, "temperature": 1.26, "vector": 1.32, "histogram": 2.66, "isotonic": 4.99},
    "CIFAR-10": {"uncalibrated": 4.60, "temperature": 0.83, "vector": 0.88, "histogram": 0.58, "isotonic": 0.81},
}
SHOWN = ("error", "ece", "mce", "nll")
DRAWS = 20  # random validation subsets per seed in experiment 5
LLM_SPLITS = 100


# ---------------------------------------------------------------- statistics

def interval(values):
    """Mean with a 95% t-interval over seeds. One seed gives no interval."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return {"mean": float(v[0]), "lo": None, "hi": None, "n": len(v)}
    half = student_t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / len(v) ** 0.5
    return {"mean": float(v.mean()), "lo": float(v.mean() - half), "hi": float(v.mean() + half), "n": len(v)}


def split_range(values):
    """Mean with the middle 95% of random splits. Splits share questions, so a t-interval would be too narrow."""
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"mean": float(v.mean()), "lo": float(lo), "hi": float(hi), "n": len(v)}


def claim(text, diffs):
    """Judge a claim from per-seed differences, signed so that positive supports the claim."""
    n = len(diffs)
    if n == 0:
        return {"claim": text, "verdict": "not run yet", "evidence": ""}
    s = interval(diffs)
    evidence = f"difference {s['mean'] * 100:+.2f} points"
    if n == 1:
        return {"claim": text, "verdict": "only 1 seed so far", "evidence": evidence}
    evidence += f", 95% CI {s['lo'] * 100:+.2f} to {s['hi'] * 100:+.2f}, {n} seeds"
    if s["lo"] > 0:
        verdict = "matched"
    elif s["mean"] > 0:
        verdict = "right direction, not conclusive"
    elif s["hi"] > 0:
        verdict = "wrong direction, not conclusive"
    else:
        verdict = "not matched"
    return {"claim": text, "verdict": verdict, "evidence": evidence}


CAUTION = ["not matched", "wrong direction, not conclusive", "right direction, not conclusive", "matched"]


def most_cautious(first, second):
    """Combine the same claim judged with two separate trainings of one of its models."""
    if first["verdict"] not in CAUTION or second["verdict"] not in CAUTION:
        return first
    verdict = min(first["verdict"], second["verdict"], key=CAUTION.index)
    return {**first, "verdict": verdict, "evidence": f"{first['evidence']}; with the second run: {second['evidence']}"}


# ---------------------------------------------------------------- cached runs

def load_runs(root, config, folder="logits"):
    """{seed: arrays} for every finished seed of a config. Repeat trainings live in logits/rerun."""
    runs = {}
    for path in sorted((Path(root) / folder).glob(f"{config}_s*.npz")):
        with np.load(path) as d:
            runs[int(path.stem.rsplit("_s", 1)[1])] = {k: d[k] for k in d.files}
    return runs


def calibrated(run, method):
    """Fit on validation, apply to test."""
    return METHODS[method]().fit(run["logits_val"], run["labels_val"]).predict_proba(run["logits_test"])


def score(run, method):
    return evaluate(calibrated(run, method), run["labels_test"], N_BINS)


def summarise(per_seed, metrics=SHOWN):
    """per_seed is {seed: metric dict}."""
    return {m: interval([r[m] for r in per_seed.values()]) for m in metrics}


def paired(a, b, metric="ece"):
    """a - b for the seeds both have."""
    return [a[s][metric] - b[s][metric] for s in sorted(a.keys() & b.keys())]


def is_synthetic(runs):
    return any(json.loads(str(r["settings"]))["dataset"] == "synthetic" for r in runs.values())


def bins_of(probs, labels):
    return reliability_bins(probs.max(1), probs.argmax(1) == labels)


# ---------------------------------------------------------------- experiments

def exp1(root):
    runs = load_runs(root, "c100_r56")
    res = {s: score(r, "uncalibrated") for s, r in runs.items()}
    out = {"title": "Is the uncalibrated network overconfident?", "tables": [], "figures": [],
           "synthetic": is_synthetic(runs)}
    out["claims"] = [claim("The uncalibrated network is overconfident",
                           [r["mean_confidence"] - r["accuracy"] for r in res.values()])]
    if runs:
        metrics = ("accuracy", "mean_confidence", "ece", "mce", "nll")
        out["tables"].append({"title": "CIFAR-100, ResNet-56", "metrics": metrics,
                              "rows": [{"label": "Uncalibrated", **summarise(res, metrics)}]})
        again = load_runs(root, "c100_r56", "logits/rerun")
        if again:
            out["tables"].append({
                "title": "The same three models trained a second time, on another machine", "metrics": SHOWN,
                "rows": [{"label": LABELS[m], **summarise({s: score(r, m) for s, r in again.items()})}
                         for m in ("uncalibrated", "temperature")]})
        seed = min(runs)
        panel = {"Uncalibrated": bins_of(calibrated(runs[seed], "uncalibrated"), runs[seed]["labels_test"])}
        out["figures"].append(plots.reliability(root, "exp1_reliability", panel,
                                                f"CIFAR-100, ResNet-56, seed {seed}", out["synthetic"]))
    return out


def exp2(root):
    out = {"title": "How do the calibration methods compare?", "tables": [], "figures": [], "claims": [],
           "temperatures": {}, "synthetic": False}
    for dataset, config in (("CIFAR-100", "c100_r56"), ("CIFAR-10", "c10_r56")):
        runs = load_runs(root, config)
        out["synthetic"] |= is_synthetic(runs)
        probs = {m: {s: calibrated(r, m) for s, r in runs.items()} for m in METHODS}
        res = {m: {s: evaluate(p, runs[s]["labels_test"]) for s, p in probs[m].items()} for m in METHODS}
        if runs:
            out["temperatures"][dataset] = [
                Temperature().fit(r["logits_val"], r["labels_val"]).T for r in runs.values()]
            out["tables"].append({
                "title": f"{dataset}, ResNet-56", "metrics": SHOWN, "paper": "Paper ECE (%), ResNet-110",
                "rows": [{"label": LABELS[m], "paper": PAPER_ECE[dataset].get(m), **summarise(res[m])} for m in METHODS]})

            def ece_with(m, n_bins):
                return interval([evaluate(p, runs[s]["labels_test"], n_bins)["ece"] for s, p in probs[m].items()])

            out["tables"].append({
                "title": f"{dataset}: ECE (%) with other bin counts", "metrics": ("10", "15", "20"),
                "rows": [{"label": LABELS[m], **{str(b): ece_with(m, b) for b in (10, 15, 20)}} for m in METHODS]})
            seed = min(runs)
            panels = {LABELS[m]: bins_of(probs[m][seed], runs[seed]["labels_test"])
                      for m in ("uncalibrated", "temperature", "histogram", "isotonic")}
            out["figures"].append(plots.reliability(
                root, f"exp2_reliability_{config.split('_')[0]}", panels, f"{dataset}, ResNet-56, seed {seed}",
                out["synthetic"]))

        on = "" if dataset == "CIFAR-100" else " (CIFAR-10)"
        un, ts, hist, size, iso = (
            res[m] for m in ("uncalibrated", "temperature", "histogram", "histogram_equal_size", "isotonic"))
        same = sum(un[s]["accuracy"] == ts[s]["accuracy"] for s in runs)
        out["claims"] += [
            claim("Temperature scaling lowers ECE" + on, paired(un, ts)),
            {"claim": "Temperature scaling leaves accuracy unchanged" + on,
             "verdict": "not run yet" if not runs else "matched" if same == len(runs) else "not matched",
             "evidence": f"identical in {same} of {len(runs)} seeds" if runs else ""},
            claim("Histogram binning raises test error" + on, paired(hist, un, "error")),
        ]
        if dataset == "CIFAR-100":  # on CIFAR-10 the paper's binning methods score slightly better than T
            out["claims"] += [
                claim("Temperature scaling has lower ECE than histogram binning", paired(hist, ts)),
                claim("The same, with equal-size bins (added after seeing the first results)", paired(size, ts)),
                claim("Temperature scaling has lower ECE than isotonic regression", paired(iso, ts)),
            ]
    return out


def _sweep(root, title, figure, axis, configs, claims):
    runs = {label: load_runs(root, c) for label, c in configs.items()}
    done = [label for label in configs if runs[label]]
    methods = ("uncalibrated", "temperature")
    res = {label: {m: {s: score(r, m) for s, r in rs.items()} for m in methods} for label, rs in runs.items()}
    out = {"title": title, "tables": [], "figures": [], "synthetic": any(map(is_synthetic, runs.values()))}
    first = {label: r["uncalibrated"] for label, r in res.items()}
    second = {label: {s: score(r, "uncalibrated") for s, r in load_runs(root, c, "logits/rerun").items()} or first[label]
              for label, c in configs.items()}
    out["claims"] = [claim(text, paired(first[worse], first[better])) for text, worse, better in claims]
    if second != first:
        out["claims"] = [most_cautious(c, claim(text, paired(second[worse], second[better])))
                         for c, (text, worse, better) in zip(out["claims"], claims)]
    if done:
        out["tables"] = [{"title": f"CIFAR-100, {LABELS[m].lower()}", "metrics": SHOWN,
                          "rows": [{"label": label, **summarise(res[label][m])} for label in done]} for m in methods]
        out["figures"].append(plots.sweep(root, figure, axis, done, {
            "Test error (%)": {"Uncalibrated": [summarise(res[d]["uncalibrated"])["error"] for d in done]},
            "ECE (%)": {LABELS[m]: [summarise(res[d][m])["ece"] for d in done] for m in methods},
        }, "CIFAR-100: mean and 95% interval over seeds", out["synthetic"]))
    return out


def exp3(root):
    return _sweep(root, "Does less weight decay worsen calibration?", "exp3_weight_decay", "Weight decay (ResNet-56)",
                  {"0": "c100_r56_wd0", "1e-4": "c100_r56", "5e-4": "c100_r56_wd5e-4"},
                  [("No weight decay gives higher ECE than 1e-4", "0", "1e-4"),
                   ("Weight decay 1e-4 gives higher ECE than 5e-4", "1e-4", "5e-4")])


def exp4(root):
    return _sweep(root, "Are deeper networks more overconfident?", "exp4_depth", "Network",
                  {"ResNet-20": "c100_r20", "ResNet-56": "c100_r56", "ResNet-110": "c100_r110"},
                  [("ResNet-56 has higher ECE than ResNet-20", "ResNet-56", "ResNet-20"),
                   ("ResNet-110 has higher ECE than ResNet-56", "ResNet-110", "ResNet-56")])


def exp5(root):
    runs = load_runs(root, "c100_r56")
    out = {"title": "How much validation data does temperature scaling need?", "tables": [], "figures": [],
           "synthetic": is_synthetic(runs)}
    text = "Our ablation: {} validation samples are enough to lower ECE"
    if not runs:
        return {**out, "claims": [claim(text.format("500"), [])]}
    base = {s: score(r, "uncalibrated") for s, r in runs.items()}
    total = min(len(r["labels_val"]) for r in runs.values())
    by_size = {}
    for n in [k for k in (500, 1000, 5000) if k < total] + [total]:
        by_size[n] = {}
        for s, r in runs.items():
            rng, draws = np.random.default_rng(s), []
            for _ in range(DRAWS if n < total else 1):
                pick = rng.choice(total, n, replace=False)
                cal = Temperature().fit(r["logits_val"][pick], r["labels_val"][pick])
                draws.append({**evaluate(cal.predict_proba(r["logits_test"]), r["labels_test"]), "T": cal.T})
            by_size[n][s] = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
            if len(draws) > 1:
                by_size[n][s]["T_sd"] = float(np.std([d["T"] for d in draws], ddof=1))
    rows = [{"label": "Uncalibrated", **summarise(base, ("ece", "nll"))}]
    for n, per_seed in by_size.items():
        shown = [m for m in ("ece", "nll", "T", "T_sd") if m in per_seed[min(per_seed)]]
        rows.append({"label": f"T fitted on {n:,}", **summarise(per_seed, shown)})
    out["tables"].append({"title": f"CIFAR-100, ResNet-56 (each size below the full set: {DRAWS} random subsets per "
                                   "seed, averaged)", "metrics": ("ece", "nll", "T", "T_sd"), "rows": rows})
    out["figures"].append(plots.sweep(
        root, "exp5_validation_size", "Validation samples used to fit T", [f"{n:,}" for n in by_size],
        {"ECE (%)": {"Temperature scaling": [r["ece"] for r in rows[1:]]}},
        "CIFAR-100, ResNet-56: mean and 95% interval over seeds", out["synthetic"]))
    smallest = min(by_size)
    out["claims"] = [claim(text.format(f"{smallest:,}"), paired(base, by_size[smallest]))]
    return out


def exp6(root):
    out = {"title": "Extension (not in the paper): does temperature scaling transfer to a small LLM?",
           "tables": [], "figures": [], "synthetic": False}
    text = "Extension: temperature scaling lowers the LLM's ECE"
    path = Path(root) / "logits" / "llm_arc.npz"
    if not path.exists():
        return {**out, "claims": [claim(text, [])]}
    with np.load(path) as d:
        z, y, mass, model = d["logits"], d["labels"], d["letter_mass"], str(d["model"])
        out["synthetic"] = bool(d["synthetic"])
    n_val = 500 if len(y) >= 1000 else len(y) // 2
    res, temps, panels = {"uncalibrated": [], "temperature": []}, [], {}
    for split in range(LLM_SPLITS):
        order = np.random.default_rng(split).permutation(len(y))
        val, test = order[:n_val], order[n_val:]
        cal = Temperature().fit(z[val], y[val])
        probs = {"uncalibrated": Uncalibrated().predict_proba(z[test]), "temperature": cal.predict_proba(z[test])}
        for m, p in probs.items():
            res[m].append(evaluate(p, y[test]))
        temps.append(cal.T)
        if split == 0:
            panels = {LABELS[m]: bins_of(p, y[test]) for m, p in probs.items()}
    metrics = ("accuracy", "mean_confidence", "ece", "nll")
    name = model.split("/")[-1]
    out["tables"].append({
        "title": f"{name}, {len(y):,} ARC-Challenge questions, {n_val} to fit T and {len(y) - n_val} to test",
        "metrics": metrics, "note": f"Mean and middle 95% of {LLM_SPLITS} random splits.",
        "rows": [{"label": LABELS[m], **{k: split_range([r[k] for r in res[m]]) for k in metrics}} for m in res]})
    out["temperatures"] = {f"{name} (mean over splits)": [float(np.mean(temps))]}
    out["letter_mass"] = float(mass.mean())
    gain = split_range([a["ece"] - b["ece"] for a, b in zip(res["uncalibrated"], res["temperature"])])
    out["claims"] = [{
        "claim": text,
        "verdict": "yes" if gain["lo"] > 0 else "on average, not in every split" if gain["mean"] > 0 else "no",
        "evidence": f"ECE drop {gain['mean'] * 100:+.2f} points, middle 95% of splits "
                    f"{gain['lo'] * 100:+.2f} to {gain['hi'] * 100:+.2f}"}]
    out["figures"].append(plots.reliability(root, "exp6_llm_reliability", panels, f"{name}, ARC-Challenge, split 0",
                                            out["synthetic"]))
    return out


EXPERIMENTS = {1: exp1, 2: exp2, 3: exp3, 4: exp4, 5: exp5, 6: exp6}


def run_experiment(number, root):
    out = {"experiment": number, **EXPERIMENTS[number](root)}
    path = Path(root) / "metrics" / f"exp{number}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", nargs="+", choices=[*map(str, EXPERIMENTS), "all"])
    p.add_argument("--smoke", action="store_true", help="read results_smoke/ and leave the README alone")
    a = p.parse_args()
    root = Path("results_smoke" if a.smoke else "results")
    for n in EXPERIMENTS if "all" in a.which else sorted(set(map(int, a.which))):
        out = run_experiment(n, root)
        print(f"\nExperiment {n}. {out['title']}")
        for c in out["claims"]:
            print(f"  {c['claim']}: {c['verdict']}" + (f" ({c['evidence']})" if c["evidence"] else ""))
    print(f"\nWrote {report.build(root)}")
    if not a.smoke:
        report.update_readme(root, Path("README.md"))
        print("Updated README.md")


if __name__ == "__main__":
    main()
