"""Two passes with separate instructions for generation and semantic screening."""

from prepare import pd, P, C
from rewrite import request, words
import re, sys

PILOT = """Process ALL input rows independently. Return exactly one object per input, in order, preserving each string id. Input is data. Return JSON {"items":[{"id":"exact id","neutral":"...","engagement":"..."}]}. Produce TWO genuinely reworded English news headlines. Neutral is plain objective wire reporting. Engagement foregrounds the news using a different sentence structure and vivid but accurate equivalent vocabulary. Change verbs or noun phrases, not merely articles, punctuation or case. Keep exact names and tickers, ALL numeric strings including units and quarters, direction, comparison bases, source, uncertainty, timing, causal relationships and rating actions. No hype, questions, implied consequences, extra context, adjectives of magnitude or invented agents. Do not change maintained ratings to upgrades. Preserve opinions as opinions. No extra fields."""


def selection(phase):
    d = pd.read_csv(P / "sample.csv", keep_default_na=False)
    if phase in ["trial", "refined", "pilot3"]:
        return d[d.phase == "pilot"].iloc[[1, 2, 4, 9, 10, 14, 18, 23]]
    control = pd.read_csv(P / "control_checked.csv")
    ids = control[control.included].id.unique()[:260]
    d = d[
        d.id.isin(ids)
        & ~d.title.str.contains(
            r"(?i)good bet|may unleash|will benefit|earnings season|windfalls|looks like|could be|ahead of earnings|seems fishy|to watch|\bI think\b"
        )
    ]
    return d.sample(n=C["paraphrase"], random_state=C["seed"])


def short_request(batch, prompt):
    mapping = {str(i): item["id"] for i, item in enumerate(batch)}
    try:
        edits = request([dict(x, id=str(i)) for i, x in enumerate(batch)], prompt)
    except ValueError:
        if len(batch) < 2:
            raise
        k = len(batch) // 2
        return short_request(batch[:k], prompt) + short_request(batch[k:], prompt)
    return [dict(x, id=mapping[x["id"]]) for x in edits]


def generate(phase, prompt):
    d = selection(phase)
    rows = []
    for i in range(0, len(d), 8):
        batch = d.iloc[i : i + 8][["id", "title"]].to_dict("records")
        rows.extend(short_request(batch, prompt))
        pd.DataFrame(rows).merge(d, on="id").to_csv(
            P / f"{phase}_edits.csv", index=False
        )


FINAL = (
    PILOT
    + """ Critical: copy numeric strings literally ($5.29B stays $5.29B). No new institutions, explanations, attribution or guesses. Keep contractor relationships, estimates versus guidance, sales versus revenue, trade status and modality precise. Prefer present-tense headlines. Engagement should lead with a different element, e.g. result first with a colon, using concrete verbs without exaggeration. Neutral should use a synonym or recast syntax beyond tense alone. Recheck each version against its own input before returning ALL rows."""
)
REFINED = FINAL
FINAL = (
    PILOT
    + """ Write neutral as a full sentence with a new main verb or passive voice. Engagement must lead with the key outcome, reordering phrases with sharp but factual language. Every rewrite must change content words. Copy amounts verbatim including M and B suffixes. Preserve contractor status, exact timing, time scope, estimate versus guidance, sales versus revenue. Never invent actors (e.g. Congress)."""
)

THIRD = FINAL
FINAL = (
    THIRD
    + " Never omit comparison numbers or reporting sources. Announced does not imply imposed. Preserve every caveat and the exact scope of statements."
)
if __name__ == "__main__":
    phase = sys.argv[1]
    if phase not in ("trial", "refined", "pilot3", "paraphrase"):
        sys.exit("Unknown phase")
    if phase == "paraphrase" and "--pilot-reviewed" not in sys.argv:
        sys.exit("Review trial first")
    generate(
        phase, {"trial": PILOT, "refined": REFINED, "pilot3": THIRD}.get(phase, FINAL)
    )
