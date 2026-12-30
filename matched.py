"""Secondary matched differences, QC flow and wording diagnostics."""

from difflib import SequenceMatcher
from analysis import OUT, paired, contrasts, inference, MODELS, STYLES
from prepare import pd, P
from rewrite import words


def summary():
    folder = OUT / "paraphrase"
    d = pd.read_csv(P / "paraphrase_checked.csv", keep_default_na=False)
    w = paired(pd.read_csv(P / "paraphrase_scores.csv", keep_default_na=False))
    ctrl = paired(pd.read_csv(P / "control_scores.csv", keep_default_na=False))
    ids = w.index[w["flags"].eq("").all(axis=1)]
    assert ctrl.loc[ids, "flags"].eq("").all().all()
    original = contrasts(w.loc[ids])
    baseline = contrasts(ctrl.loc[ids])
    pd.concat(
        [
            inference(e).assign(condition=name)
            for e, name in [
                (baseline, "formatting"),
                (original, "paraphrase"),
                (original - baseline, "paraphrase minus formatting"),
            ]
        ]
    ).to_csv(folder / "matched.csv", index=False)

    counts = []
    for stage, frame in [
        ("initial", pd.read_csv(P / "first_assessment.csv", keep_default_na=False)),
        ("repair", pd.read_csv(P / "second_assessment.csv", keep_default_na=False)),
        *(
            [("last", pd.read_csv(P / "third_assessment.csv", keep_default_na=False))]
            if (P / "third_assessment.csv").exists()
            else []
        ),
        ("final", d),
    ]:
        for s in STYLES + ["either"]:
            a = frame if s == "either" else frame[frame["style"] == s]
            n = a.id.nunique()
            rejected = a[a["flags"].ne("")].id.nunique()
            semantic = a[a["flags"].str.contains("semantic:")].id.nunique()
            counts.append(
                dict(
                    stage=stage,
                    style=s,
                    total=n,
                    flagged=rejected,
                    rate=rejected / n,
                    semantic_flags=semantic,
                )
            )
    pd.DataFrame(counts).to_csv(folder / "screening.csv", index=False)
    a = d[d.included].copy()
    a["word_edit_fraction"] = [
        1 - SequenceMatcher(None, words(x), words(y), autojunk=False).ratio()
        for x, y in zip(a.original, a.rewrite)
    ]
    a.groupby("style").word_edit_fraction.describe().to_csv(folder / "wording.csv")
    meta = a.drop_duplicates("id")
    pd.DataFrame(
        {k: [meta[k].nunique()] for k in ["id", "day", "host", "Stock_symbol", "topic"]}
    ).to_csv(folder / "coverage.csv", index=False)
    no_repair = d.groupby("id").stage.apply(lambda x: (x == "first").all())
    ids = ids.intersection(no_repair[no_repair].index)
    if len(ids):
        inference(contrasts(w.loc[ids])).to_csv(folder / "first_pass.csv", index=False)


if __name__ == "__main__":
    summary()
