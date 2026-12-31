"""Offline adjudication of the frozen sample. All row-level output stays private."""

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from analysis import OUT, P, MODELS, STYLES, paired, contrasts, inference, export
from consistency import hard_flags, words
from validate import validate


def read(name):
    return pd.read_csv(P / (name + ".csv"), keep_default_na=False, dtype={"id": str})


def join(review, verdicts):
    d = review.merge(
        verdicts, on="id", how="outer", validate="one_to_one", indicator=True
    )
    if not d._merge.eq("both").all() or d.id.eq("").any():
        raise ValueError("Missing or unmatched ID")
    cols = [s + "_human_verdict" for s in STYLES]
    if not d[cols].isin(["pass", "fail", "pending", "uncertain"]).all().all():
        raise ValueError("Unknown verdict")
    if not d[cols].eq("pass").all(axis=1).equals(d.human_pair_pass):
        raise ValueError("Pair and style verdicts disagree")
    if not d.included.equals(d.original_automated_included):
        raise ValueError("Prior screen mismatch")
    d["joint"] = d.human_pair_pass & d.included
    return d.drop(columns="_merge").set_index("id").sort_index()


def check_text(row):
    if len({tuple(words(x)) for x in (row.original, row.neutral, row.engagement)}) != 3:
        return False
    for s in STYLES:
        if set(hard_flags(row.original, row[s])) & {
            "unchanged",
            "minimal",
            "source_screen",
        }:
            return False
        if "source_screen" in row[s + "_flags"]:
            return False
    return True


def compare(w, c):
    a, b = contrasts(w), contrasts(c)
    table = pd.concat(
        [
            inference(e).assign(condition=label)
            for e, label in [
                (a, "paraphrase"),
                (b, "formatting"),
                (a - b, "difference"),
            ]
        ],
        ignore_index=True,
    )
    for m in MODELS:
        for s in STYLES:
            delta = a[m, s, "flip"] - b[m, s, "flip"]
            plus = int((delta > 0).sum())
            minus = int((delta < 0).sum())
            sel = (
                (table.condition == "difference")
                & (table.model == m)
                & (table.comparison == s)
                & (table.metric == "flip")
            )
            p = binomtest(plus, plus + minus).pvalue if plus + minus else 1.0
            table.loc[sel, ["only_paraphrase", "only_formatting", "p"]] = [
                plus,
                minus,
                p,
            ]
    p = table.p.dropna().sort_values()
    table.loc[p.index, "holm"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return table


def run():
    for phase in ("control", "paraphrase"):
        validate(phase)
    r = read("paraphrase_review").drop(columns=[s + "_human_verdict" for s in STYLES])
    d = join(r, read("headline_human_verdicts"))
    raw = read("paraphrase_scores")
    w = paired(raw)
    c = paired(read("control_scores")).loc[d.index]
    meta = read("sample").set_index("id").loc[d.index]
    if (
        not w.index.equals(d.index)
        or not meta.title.eq(d.original).all()
        or d.original.duplicated().any()
    ):
        raise ValueError("Invalid source alignment")
    for s in ["original"] + STYLES:
        if not w.text[s].eq(d[s]).all():
            raise ValueError("Review text mismatch")
    if (
        not w["flags"].eq("").all(axis=1).equals(d.included)
        or not c["flags"].eq("").all().all()
    ):
        raise ValueError("Cached screening mismatch")
    if not c.text.original.eq(d.original).all():
        raise ValueError("Control original mismatch")
    for m in MODELS:
        if (
            not np.allclose(c[m].original, w[m].original, atol=1e-5)
            or not c[m + "_class"].original.eq(w[m + "_class"].original).all()
        ):
            raise ValueError("Inconsistent original scores")
    d["quality_pass"] = d.apply(check_text, axis=1)
    d.to_csv(P / "joined_review.csv")
    if (len(d), d.human_pair_pass.sum(), d.joint.sum()) != (150, 106, 94) or not d.loc[
        d.human_pair_pass, "quality_pass"
    ].all():
        raise ValueError(
            "Review sample or quality exception, inspect joined_review.csv"
        )
    d.groupby(
        [
            "included",
            "neutral_human_verdict",
            "engagement_human_verdict",
            "human_pair_pass",
        ]
    ).size().rename("pairs").to_csv(OUT / "agreement.csv")
    for name, mask in [("human", d.human_pair_pass), ("joint", d.joint)]:
        ids = d.index[mask]
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        sample = w.loc[ids]
        export(raw[raw.id.isin(ids)], meta, sample, sample, dest)
        compare(sample, c.loc[ids]).to_csv(dest / "matched.csv", index=False)
        meta.loc[ids, ["day", "host", "Stock_symbol", "topic"]].nunique().rename(
            "unique"
        ).to_csv(dest / "coverage.csv")
        print(name, len(ids))

    from figures import matched_plot

    matched_plot(OUT)


if __name__ == "__main__":
    run()
