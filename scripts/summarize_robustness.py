"""Tables with 95% confidence intervals from the robustness JSONL files.

    python -m scripts.summarize_robustness --main docs/robustness/main.jsonl \
        --ablations docs/robustness/ablations.jsonl > docs/robustness/summary.txt

Accuracies are in percent. "+/-" is the half-width of a 95% Student-t interval across seeds.
Differences are paired by seed: mean difference, its interval, paired t-test p, and in how
many seeds the second method won.
"""
import argparse
import json
from collections import defaultdict

import numpy as np

from vtts import corruptions as C
from vtts.stats import fmt, mean_ci, paired_diff


def load(path):
    acc = {}
    for line in open(path):
        r = json.loads(line)
        acc[(r["model"], r["seed"], r["method"], r["corruption"], r["severity"])] = r["correct"] / r["n"]
    return acc


def per_seed(acc, model, method, seeds, sets):
    """Mean accuracy over `sets` for each seed (a list, in seed order)."""
    return [float(np.mean([acc[(model, s, method, c, v)] for c, v in sets])) for s in seeds]


def table(acc, models, methods, seeds, columns, title):
    print(f"\n## {title}")
    print("model       method         " + "".join(f"{name:>18}" for name, _ in columns))
    for m in models:
        for meth in methods:
            cells = []
            for _, sets in columns:
                try:
                    cells.append(fmt(*mean_ci(per_seed(acc, m, meth, seeds, sets))))
                except KeyError:
                    cells.append("n/a")
            print(f"{m:<11} {meth:<14} " + "".join(f"{c:>18}" for c in cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--ablations")
    a = ap.parse_args()
    acc = load(a.main)
    models = sorted({k[0] for k in acc}, key=lambda m: m != "scratch")
    seeds = sorted({k[1] for k in acc})
    methods = ["none", "bn", "tent", "fewshot"]
    sev5 = [(c, 5) for c in C.CORRUPTIONS]
    all60 = [(c, s) for c in C.CORRUPTIONS for s in C.SEVERITIES]
    clean = [("clean", 0)]
    n = len(seeds)
    print(f"# Robustness, main comparison: {len(models)} models x {n} seeds x {len(methods)} methods; "
          f"test set of {next(iter(json.loads(l)['n'] for l in open(a.main)))} images; mean over seeds, 95% t interval ({n - 1} df)")

    table(acc, models, methods, seeds, [("clean", clean), ("severity 5 (12)", sev5), ("all 60 sets", all60)],
          "Headline accuracy (%)")
    table(acc, models, methods, seeds,
          [(f"severity {s}", [(c, s) for c in C.CORRUPTIONS]) for s in C.SEVERITIES], "By severity, mean of 12 corruptions (%)")
    table(acc, models, methods, seeds,
          [(fam, [(c, 5) for c in cs]) for fam, cs in C.FAMILIES.items()], "By family at severity 5 (%)")

    print("\n## Paired differences (percentage points, second minus first)")
    pairs = [("none", "bn"), ("bn", "tent"), ("none", "tent"), ("tent", "fewshot"), ("none", "fewshot")]
    for m in models:
        for name, sets in (("clean", clean), ("severity 5", sev5), ("all 60", all60)):
            for p, q in pairs:
                d = paired_diff(per_seed(acc, m, p, seeds, sets), per_seed(acc, m, q, seeds, sets))
                print(f"{m:<11} {name:<11} {q:>8} - {p:<8} {d['mean'] * 100:+6.2f} +/- {d['ci'] * 100:.2f}  "
                      f"p={d['p']:.2g}  {q} better in {d['wins']}/{d['n']} seeds")
        for fam, cs in C.FAMILIES.items():
            sets = [(c, 5) for c in cs]
            d = paired_diff(per_seed(acc, m, "none", seeds, sets), per_seed(acc, m, "bn", seeds, sets))
            print(f"{m:<11} sev5 {fam:<7}       bn - none     {d['mean'] * 100:+6.2f} +/- {d['ci'] * 100:.2f}  "
                  f"bn better in {d['wins']}/{d['n']} seeds")

    print("\n## Pretrained minus scratch (unpaired: different source models), points")
    if "pretrained" in models and "scratch" in models:
        for meth in methods:
            for name, sets in (("clean", clean), ("severity 5", sev5)):
                ps = per_seed(acc, "pretrained", meth, seeds, sets)
                ss = per_seed(acc, "scratch", meth, seeds, sets)
                print(f"{meth:<8} {name:<11} pretrained {fmt(*mean_ci(ps))}  scratch {fmt(*mean_ci(ss))}  "
                      f"gap {100 * (np.mean(ps) - np.mean(ss)):+.1f}")
        for name, sets in (("severity 5", sev5), ("all 60", all60)):
            for q in ("bn", "tent"):
                gain = {m: np.mean(per_seed(acc, m, q, seeds, sets)) - np.mean(per_seed(acc, m, "none", seeds, sets))
                        for m in ("scratch", "pretrained")}
                print(f"gain of {q:<4} over none, {name:<10}: scratch {gain['scratch'] * 100:+.2f}  "
                      f"pretrained {gain['pretrained'] * 100:+.2f}")
        for name, sets in (("severity 5", sev5),):
            drop = {m: np.mean(per_seed(acc, m, "none", seeds, clean)) - np.mean(per_seed(acc, m, "none", seeds, sets))
                    for m in ("scratch", "pretrained")}
            print(f"drop from clean to {name} without adaptation: scratch {drop['scratch'] * 100:.1f} points, "
                  f"pretrained {drop['pretrained'] * 100:.1f} points")

    print("\n## Per corruption at severity 5 (%), mean over seeds")
    print("model       method    " + "".join(f"{c[:10]:>11}" for c in C.CORRUPTIONS))
    for m in models:
        for meth in methods:
            vals = [100 * np.mean([acc[(m, s, meth, c, 5)] for s in seeds]) for c in C.CORRUPTIONS]
            print(f"{m:<11} {meth:<9} " + "".join(f"{v:>11.1f}" for v in vals))

    if a.ablations:
        ab = load(a.ablations)
        aseeds = sorted({k[1] for k in ab})
        def order(v):  # method, then the numeric setting (8 before 16), head-only after all-weights
            import re
            num = re.findall(r"=([0-9.e-]+)", v)
            return (v.split("[")[0], "head" in v, "sorted" in v, float(num[0]) if num else 0.0)
        variants = sorted({k[2] for k in ab}, key=order)
        merged = {**acc, **ab}
        print(f"\n# Ablations: scratch model, seeds {aseeds}, severity 5, mean of 12 corruptions "
              f"(rows without brackets are the main-run settings for the same seeds)")
        rows = ["none", "bn"] + [v for v in variants if v.startswith("bn")] + ["tent"] + \
               [v for v in variants if v.startswith("tent")] + ["fewshot"] + [v for v in variants if v.startswith("fewshot")]
        for meth in rows:
            vals = per_seed(merged, "scratch", meth, aseeds, sev5)
            line = f"{meth:<20} {fmt(*mean_ci(vals)):>16}"
            if ("scratch", aseeds[0], meth, "clean", 0) in merged:
                line += f"   clean {fmt(*mean_ci(per_seed(merged, 'scratch', meth, aseeds, clean)))}"
            print(line)


if __name__ == "__main__":
    main()
