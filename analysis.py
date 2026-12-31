"""Inference on within-headline contrasts."""

import numpy as np
from scipy.stats import binomtest
from prepare import C, P, pd, pathlib

MODELS = ["VADER", "FinBERT"]
STYLES = ["neutral", "engagement"]
OUT = pathlib.Path("results")


def paired(d):
    if d.duplicated(["id", "style"]).any():
        raise ValueError("Duplicate observation")
    w = d.set_index(["id", "style"]).unstack()
    if set(d["style"]) != set(STYLES + ["original"]) or w.isna().any().any():
        raise ValueError("Incomplete triplet")
    return w


def contrasts(w):
    effects = {}
    for m in MODELS:
        for s in STYLES:
            delta = w[m][s] - w[m].original
            effects[m, s, "signed"] = delta
            effects[m, s, "absolute"] = delta.abs()
            effects[m, s, "flip"] = (
                w[m + "_class"][s] != w[m + "_class"].original
            ).astype(float)
        for metric in ["signed", "absolute", "flip"]:
            effects[m, "engagement-neutral", metric] = (
                effects[m, "engagement", metric] - effects[m, "neutral", metric]
            )
    for s in STYLES + ["engagement-neutral"]:
        effects["VADER-FinBERT", s, "flip"] = (
            effects["VADER", s, "flip"] - effects["FinBERT", s, "flip"]
        )
    return pd.DataFrame(effects)


def inference(e, groups=None):
    rng = np.random.default_rng(C["seed"])
    vals = e.to_numpy()
    n = len(vals)
    if groups is None:
        groups = np.arange(n)
    codes, labels = pd.factorize(np.asarray(groups))
    k = len(labels)
    sums = np.zeros((k, vals.shape[1]))
    np.add.at(sums, codes, vals)
    counts = np.bincount(codes)
    draw = rng.integers(k, size=(C["bootstrap"], k))
    weights = np.zeros((len(draw), k), dtype=np.int32)
    np.add.at(weights, (np.arange(len(draw))[:, None], draw), 1)
    boot = (weights @ sums) / (weights @ counts)[:, None]
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    out = pd.DataFrame(e.columns.tolist(), columns=["model", "comparison", "metric"])
    out["n"] = n
    out["clusters"] = k
    out["mean"] = vals.mean(axis=0)
    out["low"] = lo
    out["high"] = hi
    return out


def tests(e, out):
    rng = np.random.default_rng(C["seed"])
    signs = rng.choice([-1.0, 1.0], (20000, len(e)))
    for i, ((m, s, t), v) in enumerate(e.items()):
        if s in STYLES and m in MODELS and t != "signed":
            continue
        if t == "flip" and m + " " + s != "VADER-FinBERT engagement-neutral":
            n = int(v.ne(0).sum())
            p = binomtest(int(v.gt(0).sum()), n).pvalue if n else 1.0
            method = "exact McNemar"
        else:
            p = (1 + np.sum(abs(signs @ v.values) >= abs(v.sum()) - 1e-12)) / (
                len(signs) + 1
            )
            method = "paired sign permutation"
        out.loc[i, ["test", "p"]] = [method, p]
    p = out.p.dropna().sort_values()
    out.loc[p.index, "holm"] = np.minimum(1, (p * np.arange(len(p), 0, -1)).cummax())
    return out


def run(phase):
    dest = OUT / phase
    dest.mkdir(exist_ok=True, parents=True)
    d = pd.read_csv(P / f"{phase}_scores.csv", keep_default_na=False)
    meta = pd.read_csv(P / "sample.csv", keep_default_na=False).set_index("id")
    w = paired(d)
    clean = w[w["flags"].eq("").all(axis=1)]
    if clean.empty:
        raise ValueError("No eligible observations")
    export(d, meta, w, clean, dest)


def export(d, meta, w, clean, dest):
    e = contrasts(clean)
    main = tests(e, inference(e))
    main.to_csv(dest / "effects.csv", index=False)
    sensitivity = []
    for key, frame, group in [
        ("all", w, None),
        ("ticker", clean, "Stock_symbol"),
        ("day", clean, "day"),
        ("domain", clean, "host"),
    ]:
        g = None if group is None else meta.loc[frame.index, group]
        sensitivity.append(inference(contrasts(frame), g).assign(scenario=key))
    pd.concat(sensitivity).to_csv(dest / "sensitivity.csv", index=False)
    d = d[d.id.isin(clean.index)]
    pd.concat(
        [d.groupby("style")[m].describe().assign(model=m) for m in MODELS]
    ).to_csv(dest / "distribution.csv")
    pd.concat(
        [
            d.groupby(["style", m + "_class"])
            .size()
            .rename_axis(["style", "label"])
            .reset_index(name="count")
            .assign(model=m)
            for m in MODELS
        ]
    ).to_csv(dest / "classes.csv", index=False)
    from figures import plot

    plot(clean, main, dest)


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
