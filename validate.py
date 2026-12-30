"""Independent checks on the local score file and exported aggregates."""

import numpy as np
from prepare import pd, P, C, pathlib
from analysis import MODELS, STYLES, paired, OUT


def validate(phase):
    folder = OUT / phase
    d = pd.read_csv(P / f"{phase}_scores.csv", keep_default_na=False)
    a = pd.read_csv(P / f"{phase}_checked.csv", keep_default_na=False)
    assert len(d) == 3 * C[phase]
    assert len(a) * 3 == len(d) * 2
    assert d.text.str.strip().ne("").all()
    assert d[MODELS].abs().le(1).all().all()
    probs = d[["positive", "negative", "neutral"]]
    assert np.allclose(probs.sum(axis=1), 1)
    assert np.allclose(probs.positive - probs.negative, d.FinBERT)
    assert probs.idxmax(axis=1).eq(d.FinBERT_class).all()
    assert (
        np.select(
            [d.VADER >= 0.05, d.VADER <= -0.05], ["positive", "negative"], "neutral"
        )
        == d.VADER_class
    ).all()
    w = paired(d)
    w = w[w["flags"].eq("").all(axis=1)]
    assert set(w.index) == set(a[a.included].id)
    effects = pd.read_csv(folder / "effects.csv")
    assert effects.n.eq(len(w)).all()
    assert effects.holm.dropna().between(0, 1).all()
    tables = pd.read_csv(folder / "transitions.csv")
    for m in MODELS:
        for s in STYLES:
            v = tables.query("model==@m and style==@s").set_index("rewrite")[
                ["negative", "neutral", "positive"]
            ]
            assert v.values.sum() == len(w)
            flip = 1 - np.trace(v.values) / len(w)
            expected = effects.query("model==@m and comparison==@s and metric=='flip'")[
                "mean"
            ].item()
            assert np.isclose(flip, expected)
    assert len(list(folder.glob("*.png"))) == len(list(folder.glob("*.pdf"))) == 5
    print(phase, len(w), "screened triplets verified")


if __name__ == "__main__":
    import sys

    validate(sys.argv[1])
