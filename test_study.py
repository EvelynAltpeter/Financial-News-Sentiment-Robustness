import pytest
from unittest.mock import Mock
from types import SimpleNamespace
import numpy as np
import pandas as pd
import rewrite
from audit import check
from score import label
from analysis import paired, contrasts, inference, tests as evaluate


@pytest.mark.parametrize(
    "a,b,issue",
    [
        ("Acme rises 3%", "Acme rises 5%!", "numbers"),
        ("Acme may rise", "Acme rises!", "qualifiers"),
        ("Acme beats Foo", "Foo beats Acme!", "content"),
        ("Acme cuts outlook", "Acme raises outlook!", "content"),
        ("Acme reports $5", "Acme reports 5!", "symbols"),
        ("Acme reports $5", "Acme Reports $5!", ""),
    ],
)
def test_checks(a, b, issue):
    f = check(SimpleNamespace(original=a, rewrite=b, style="engagement"))
    assert issue in f if issue else not f


def test_cache_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(rewrite, "P", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(rewrite.time, "sleep", Mock())
    response = Mock(status_code=200, headers={})
    response.json.return_value = {
        "model": rewrite.C["model"],
        "choices": [
            {
                "message": {
                    "content": '{"items":[{"id":"abc","neutral":"X.","engagement":"X!"}]}'
                }
            }
        ],
    }
    post = Mock(
        side_effect=[
            Mock(status_code=429, headers={"retry-after": "2"}, text=""),
            response,
        ]
    )
    monkeypatch.setattr(rewrite.requests, "post", post)
    batch = [{"id": "abc", "title": "X"}]
    assert rewrite.request(batch) == rewrite.request(batch)
    assert post.call_count == 2


def test_boundary():
    assert [label(v) for v in [-0.05, -0.049, 0, 0.049, 0.05]] == [
        "negative",
        "neutral",
        "neutral",
        "neutral",
        "positive",
    ]


def test_pairing():
    d = pd.DataFrame(
        dict(
            id=["a"] * 3 + ["b"] * 3,
            style=["original", "neutral", "engagement"] * 2,
            VADER=[0, 0, 0.5, 0, 0, -0.5],
            FinBERT=[0] * 6,
        )
    )
    for m in ["VADER", "FinBERT"]:
        d[m + "_class"] = d[m].map(label)
    with pytest.raises(ValueError):
        paired(d.iloc[:-1])
    with pytest.raises(ValueError):
        paired(pd.concat([d, d]))
    e = contrasts(paired(d.sample(frac=1)))
    assert e["VADER", "engagement", "signed"].mean() == 0
    assert e["VADER", "engagement", "absolute"].mean() == 0.5
    assert e["VADER-FinBERT", "engagement", "flip"].mean() == 1
    out = evaluate(e, inference(e))
    assert (out.holm.dropna() >= out.p.dropna()).all()
    assert np.allclose(inference(e, ["a", "a"]).low, out["mean"])


def test_paraphrase_guardrails():
    from consistency import hard_flags

    assert not hard_flags("Acme buys XYZ for $2M", "XYZ purchased by Acme for $2M")
    assert "numbers" in hard_flags("EPS $2 beats $1", "EPS beats estimates at $2")
    assert "unchanged" in hard_flags("Acme Buys XYZ", "Acme buys XYZ!")
    assert "ticker" in hard_flags("Acme (ACME) slips", "Acme falls")
    assert "causality" in hard_flags("Acme rises after deal", "Deal drives Acme higher")


def test_short_ids(monkeypatch):
    import paraphrase

    def fake(batch, prompt):
        return [{"id": r["id"], "neutral": r["title"]} for r in reversed(batch)]

    monkeypatch.setattr(paraphrase, "request", fake)
    batch = [{"id": "xyz", "title": "a"}, {"id": "abc", "title": "b"}]
    assert paraphrase.short_request(batch, "mock") == [
        {"id": "abc", "neutral": "b"},
        {"id": "xyz", "neutral": "a"},
    ]


def test_semantic_judge_and_retained_notes(tmp_path, monkeypatch):
    import consistency as c
    import hashlib

    monkeypatch.setattr(c, "P", tmp_path)
    d = pd.DataFrame(
        [
            dict(
                id="12",
                title="Revenue may rise",
                neutral="Sales might grow",
                engagement="Sales soar",
            )
        ]
    )
    monkeypatch.setattr(
        c,
        "short_request",
        lambda batch, prompt: [
            dict(id="12", neutral="ok", engagement="lost uncertainty")
        ],
    )
    key = hashlib.sha256(b"12Sales might grow").hexdigest()
    monkeypatch.setattr(c, "NOTES", {key: "terminology"})
    result = c.assess(d, "sample")
    assert "terminology" in result["flags"].iloc[0]
    assert "lost uncertainty" in result["flags"].iloc[1]
    assert (tmp_path / "sample_assessment.csv").exists()


def test_partial_batch_split(monkeypatch):
    import paraphrase as p

    def mock(batch, prompt):
        if len(batch) > 1:
            raise ValueError("IDs")
        return batch

    monkeypatch.setattr(p, "request", mock)
    rows = [dict(id="k"), dict(id="l")]
    assert p.short_request(rows, "fake") == rows
