import pytest
import pandas as pd
from adjudicate import join, check_text, OUT, MODELS, STYLES
from types import SimpleNamespace


def inputs():
    r = pd.DataFrame(dict(id=["x", "y", "z"], included=[False, True, True]))
    v = pd.DataFrame(
        dict(
            id=r.id,
            original_automated_included=r.included,
            neutral_human_verdict=["pass", "pending", "pass"],
            engagement_human_verdict=["pass", "pass", "uncertain"],
            human_pair_pass=[True, False, False],
        )
    )
    return r, v


def test_preserve_verdicts():
    r, v = inputs()
    a = join(r, v.iloc[::-1])
    assert a.human_pair_pass.tolist() == [True, False, False]
    assert not a.joint.any()
    assert a.loc["z", "engagement_human_verdict"] == "uncertain"


@pytest.mark.parametrize("issue", ["duplicate", "missing", "pair", "prior"])
def test_invalid_review(issue):
    r, v = inputs()
    if issue == "duplicate":
        v = pd.concat([v, v])
    if issue == "missing":
        v = v.iloc[:-1]
    if issue == "pair":
        v.loc[1, "human_pair_pass"] = True
    if issue == "prior":
        v.loc[0, "original_automated_included"] = True
    with pytest.raises(ValueError):
        join(r, v)


def test_format_only():
    row = SimpleNamespace(
        original="Acme rises",
        neutral="Acme advances",
        engagement="ACME RISES!",
        neutral_flags="",
        engagement_flags="",
    )
    assert not check_text(row)


@pytest.mark.parametrize("phase,n", [("human", 106), ("joint", 94)])
def test_public_tables(phase, n):
    folder = OUT / phase
    m = pd.read_csv(folder / "matched.csv")
    e = pd.read_csv(folder / "effects.csv")
    assert e.n.eq(n).all() and e.holm.count() == 13 and m.holm.count() == 4
    t = pd.read_csv(folder / "transitions.csv")
    for model in MODELS:
        for style in STYLES:
            a = t[(t.model == model) & (t["style"] == style)].set_index("rewrite")
            diag = sum(a.loc[k, k] for k in ["positive", "negative", "neutral"])
            b = m[
                (m.model == model) & (m.comparison == style) & (m.metric == "flip")
            ].set_index("condition")
            assert n - diag == pytest.approx(n * b.loc["paraphrase", "mean"])
            d = b.loc["difference"]
            assert d["mean"] == pytest.approx(
                d.only_paraphrase / n - d.only_formatting / n
            )
            assert d["mean"] == pytest.approx(
                b.loc["paraphrase", "mean"] - b.loc["formatting", "mean"]
            )
