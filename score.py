from prepare import C, P, pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import torch
from transformers import BertForSequenceClassification, BertTokenizerFast


def label(x):
    return "positive" if x >= 0.05 else "negative" if x <= -0.05 else "neutral"


def load_models():
    v = SentimentIntensityAnalyzer()
    torch.set_num_threads(3)
    model = BertForSequenceClassification.from_pretrained(P / "model").eval()
    tok = BertTokenizerFast.from_pretrained(P / "model")
    return v, model, tok


def score(d, models):
    v, model, tok = models
    d["VADER"] = d.text.map(lambda t: v.polarity_scores(t)["compound"])
    d["VADER_class"] = d.VADER.map(label)
    probs = []
    with torch.inference_mode():
        for i in range(0, len(d), 24):
            x = tok(d.text.iloc[i : i + 24].tolist(), padding=True, return_tensors="pt")
            probs.extend(model(**x).logits.softmax(-1).tolist())
    f = pd.DataFrame(probs, columns=[model.config.id2label[i] for i in range(3)])
    d["FinBERT"] = f.positive - f.negative
    d["FinBERT_class"] = f.idxmax(axis=1)
    return d.join(f)


def run(phase, watch=False):
    import time
    from audit import audit
    from prepare import C

    models = load_models()
    results = []
    done = 0
    target = C[phase]
    while True:
        if phase != "paraphrase":
            audit(phase)
        a = pd.read_csv(P / f"{phase}_checked.csv", keep_default_na=False)
        d = pd.read_csv(P / "sample.csv", keep_default_na=False)
        ids = a.id.unique()
        for start in range(done, len(ids), 10):
            chunk = a[a.id.isin(ids[start : start + 10])]
            originals = (
                d[d.id.isin(chunk.id)][["id", "title"]]
                .rename(columns={"title": "text"})
                .assign(style="original", flags="")
            )
            data = pd.concat(
                [
                    originals,
                    chunk[["id", "style", "rewrite", "flags"]].rename(
                        columns={"rewrite": "text"}
                    ),
                ],
                ignore_index=True,
            )
            results.append(score(data, models))
            done += len(originals)
            pd.concat(results).to_csv(P / f"{phase}_scores.csv", index=False)
        if done >= target or not watch:
            break
        time.sleep(20)


if __name__ == "__main__":
    import sys

    run(sys.argv[1], "--watch" in sys.argv)
