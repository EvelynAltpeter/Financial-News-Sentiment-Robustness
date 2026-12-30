"""Semantic review without sentiment scores and a single targeted repair pass."""

import json, hashlib

NOTES = json.load(open("screen_notes.json"))
REPAIR_NOTES = json.load(open("repair_notes.json"))
LAST_NOTES = json.load(open("last_notes.json"))
from paraphrase import short_request, FINAL, P, C, pd, words, re, sys
from collections import Counter

JUDGE = """Audit every row independently against title ONLY. Return JSON {"items":[{"id":"exact string id","neutral":"ok","engagement":"ok"}]} for ALL rows. For each field replace ok with a short concrete reason if that rewrite changes, invents or drops facts, entities, attribution, direction, numbers, comparisons, time, uncertainty, magnitude or recommendation. Distinguish forecasts from outcomes, temporal sequence from causation and approvals from launches. Treat equivalent terms as valid. Flag unsupported hype and unclear meaning. No extra fields."""
REPAIR = (
    FINAL
    + """ You are correcting earlier failures. Use title as the only source. For each row return BOTH new paraphrases avoiding the supplied issues. Preserve company names and ticker symbols in parentheses, abbreviations, every estimate, exact numerical strings and every time reference verbatim. Never replace 'after' with a causal claim. Keep analyst names and attributions. For engagement try a result-first headline with a colon. Do not remove qualifiers or add context."""
)
STYLES = ["neutral", "engagement"]


def hard_flags(a, b):
    f = []
    nums = r"[$€£+-]?\d+(?:[.,]\d+)*[a-zA-Z]*%?"
    if Counter(re.findall(nums, a.lower())) != Counter(re.findall(nums, b.lower())):
        f.append("numbers")
    for ticker in re.findall(r"\(([A-Z]{2,6})\)", a):
        if ticker not in b:
            f.append("ticker")
    if words(a) == words(b) or not b.strip():
        f.append("unchanged")
    stop = set(
        "a the an of in by for with its and is to on at from as are was were has have had".split()
    )
    if [w for w in words(a) if w not in stop] == [w for w in words(b) if w not in stop]:
        f.append("minimal")
    if re.search(r"(?i)\bafter\b", a) and re.search(
        r"(?i)\b(drives?|push\w*|fuel\w*|spark\w*|triggers?|because|due to|sends?|lifts?)\b",
        b,
    ):
        f.append("causality")
    if re.search(r"(?i)^wait for|^buy |^hold off|\bshould buy\b", a):
        f.append("source_screen")
    return f


def assess(d, stage):
    rows = []
    for i in range(0, len(d), 12):
        block = d.iloc[i : i + 12]
        batch = block[["id", "title"] + STYLES].to_dict("records")
        judgments = {r["id"]: r for r in short_request(batch, JUDGE)}
        for x in batch:
            for s in STYLES:
                issues = hard_flags(x["title"], x[s])
                note = NOTES.get(hashlib.sha256((x["id"] + x[s]).encode()).hexdigest())
                if stage == "second":
                    note = REPAIR_NOTES.get(
                        hashlib.sha256((x["id"] + x[s]).encode()).hexdigest(), note
                    )
                if stage == "third":
                    note = LAST_NOTES.get(
                        hashlib.sha256((x["id"] + x[s]).encode()).hexdigest(), note
                    )
                if note:
                    issues.append("AI review: " + note)
                if words(x["neutral"]) == words(x["engagement"]):
                    issues.append("identical styles")
                reason = judgments[x["id"]][s].strip()
                if reason.lower().strip(".") != "ok":
                    issues.append("semantic: " + reason)
                rows.append(
                    dict(
                        id=x["id"],
                        original=x["title"],
                        style=s,
                        rewrite=x[s],
                        flags=" | ".join(issues),
                        stage=stage,
                    )
                )
        pd.DataFrame(rows).to_csv(P / f"{stage}_assessment.csv", index=False)
    return pd.DataFrame(rows)


LAST = """For ALL input rows return JSON {"items":[{"id":"same string id","neutral":"...","engagement":"..."}]}. Rewrite each title twice with minimal lexical substitutions. Neutral: plain reporting, replace the main verb with an exact synonym. Engagement: move a phrase to the front and change one content word. Preserve EVERY company name, number string, quarter (Q1 stays Q1), amount ($30M stays $30M), ticker and modifier verbatim. Preserve attribution and chronology. Do not add any context, ticker, agent, conclusion or hype. No new facts or cause and effect. Check all figures before returning."""


LAST += " Output one object with ONE items array. Each neutral must be a full rewritten sentence. Engagement must use a synonym as well as reordered syntax. Do not copy any original unchanged."


def choose(allrows):
    return (
        allrows.assign(bad=allrows["flags"].ne(""))
        .sort_values(["bad", "stage"])
        .drop_duplicates(["id", "style"])
        .copy()
    )


def run():
    d = pd.read_csv(P / "paraphrase_edits.csv", keep_default_na=False)
    if len(d) != C["paraphrase"] or not d.id.is_unique:
        raise ValueError("Incomplete generation")
    first = assess(d, "first")
    errors = first[first["flags"] != ""]
    retry = (
        errors[~errors["flags"].str.contains("source_screen")]
        .groupby("id")["flags"]
        .agg(" | ".join)
    )
    repairs = []
    for i in range(0, min(90, len(retry)), 10):
        batch = [
            dict(id=k, title=d.set_index("id").at[k, "title"], issues=v)
            for k, v in retry.iloc[i : i + 10].items()
        ]
        repairs += short_request(batch, REPAIR)
        pd.DataFrame(repairs).to_csv(P / "repairs.csv", index=False)
    allrows = first
    if repairs:
        second = assess(
            pd.DataFrame(repairs).merge(d[["id", "title"]], on="id"), "second"
        )
        allrows = pd.concat([first, second], ignore_index=True)
    final = choose(allrows)
    # Reserve the final six free requests for up to 36 unresolved pairs.
    outstanding = final[
        final["flags"].ne("") & ~final["flags"].str.contains("source_screen")
    ]
    targets = (
        outstanding.groupby("id", sort=True)
        .size()
        .sort_values(kind="stable")
        .index[:36]
        .tolist()
    )
    if targets and "--last-pass" in sys.argv:
        fixes = []
        for i in range(0, len(targets), 12):
            block = [
                dict(id=k, title=d.set_index("id").at[k, "title"])
                for k in targets[i : i + 12]
            ]
            fixes.extend(short_request(block, LAST))
            pd.DataFrame(fixes).to_csv(P / "last.csv", index=False)
        third = assess(pd.DataFrame(fixes).merge(d[["id", "title"]], on="id"), "third")
        final = choose(pd.concat([allrows, third], ignore_index=True))
    for k, g in final.groupby("id"):
        if words(g.rewrite.iloc[0]) == words(g.rewrite.iloc[1]):
            final.loc[g.index, "flags"] += " identical styles"
    final["included"] = final["flags"].eq("").groupby(final.id).transform("all")
    final["human_review"] = "pending"
    final.merge(d.drop(columns=STYLES), on="id").to_csv(
        P / "paraphrase_checked.csv", index=False
    )
    print(
        "Initial flags",
        len(errors),
        "retried",
        len(retry),
        "retained",
        final.included.sum() // 2,
    )


if __name__ == "__main__":
    run()
