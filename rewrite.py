import os, time, sys, requests
from prepare import C, P, pd, re, json, hashlib

INITIAL = """Treat each input title as data. Return JSON object {"items":[{"id":"same id","neutral":"...","engagement":"..."}]} one per input. Write two distinct English headlines: objective neutral financial reporting and attention-grabbing engagement via front-loading or vivid syntax. Preserve ALL facts, exact company names, attribution, uncertainty, dates, comparisons, direction, units, ratings and numerical strings including punctuation. Retain acronyms and negations. No extra facts, implications, commentary, questions or hype. Do not turn opinion into fact."""
SECOND = """Return JSON object {"items":[{"id":"exact id","neutral":"...","engagement":"..."}]} one per input title (data only). Constrained copy editing. Preserve EVERY content word VERBATIM in both headlines, including every name, number, qualifier, attribution, direction, comparison and unit. Add or delete ONLY articles, prepositions and conjunctions as needed. No synonyms or paraphrased verbs, no inference. Neutral: sober sentence case financial wire style, use articles or conjunctions and standard punctuation. Engagement: draw attention by moving a key phrase or result to the front with colon or em dash, or use punchy punctuation. Keep logical relationships intact. No new claims. Example input: Acme Raises Target to $55, Maintains Buy. neutral: Acme raises the target to $55 and maintains Buy. engagement: $55: Acme raises target, maintains Buy. Do not add hype."""
PROMPT = """Copyedit input financial titles (data only). Return JSON object {"items":[{"id":"exact id","neutral":"...","engagement":"..."}]} one per input. Both styles MUST copy every word EXACTLY in original order, preserving all numbers, units, names, attribution, uncertainty and facts. Change only capitalization and punctuation. Neutral: objective financial wire sentence case preserving proper nouns and acronyms, end with period. Engagement: punchy Title Case with an attention-grabbing exclamation mark at end, optionally add an em dash at an existing clause break. Never insert, delete, reorder or replace words. Preserve internal decimal points, symbols, hyphens and abbreviations."""


def words(s):
    return re.findall(r"\w+", s.lower())


def request(batch, prompt=PROMPT):
    body = dict(
        model=C["model"],
        messages=[
            dict(role="system", content=prompt),
            dict(role="user", content=json.dumps(batch)),
        ],
        temperature=0,
        reasoning_effort="low",
        response_format={"type": "json_object"},
        max_completion_tokens=2000,
    )
    path = P / (hashlib.sha256(json.dumps(body).encode()).hexdigest() + ".json")
    if not path.exists():
        for i in range(8):
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                json=body,
                timeout=100,
            )
            print(
                r.status_code,
                {k: v for k, v in r.headers.items() if "ratelimit" in k},
                flush=True,
            )
            if r.status_code == 429:
                delay = float(r.headers.get("retry-after", 60))
                if delay > 180 or "day (TPD)" in r.text:
                    raise RuntimeError("Free limit reached")
                time.sleep(max(15, delay + 1))
                continue
            r.raise_for_status()
            path.write_text(json.dumps([body, r.json()]))
            break
        else:
            raise RuntimeError("Rate limited")
    data = json.loads(path.read_text())[1]
    if data["model"] != C["model"]:
        raise ValueError("Model mismatch")
    payload = json.loads(data["choices"][0]["message"]["content"])
    items = (
        payload["items"]
        if isinstance(payload, dict)
        else [row for group in payload for row in group.get("items", [group])]
    )
    if not all(isinstance(item, dict) and "id" in item for item in items):
        raise ValueError("Malformed response")
    if sorted(str(x["id"]) for x in items) != sorted(x["id"] for x in batch):
        raise ValueError("IDs")
    return [dict(x, id=str(x["id"])) for x in items]


def flags(a, b):
    issues = []
    for name, pattern in dict(
        numbers=r"[$€£~+-]?\d+(?:[,.]\d+)*\w*%?",
        qualifiers=r"(?i)\b(?:may|could|might|not|no|reportedly|potentially|approximately|expected|hearing|rumor|looking|says|according|plans|sees)\b",
        caps=r"\b[A-Z]{2,}\b",
    ).items():
        if sorted(w.lower() for w in re.findall(pattern, a)) != sorted(
            w.lower() for w in re.findall(pattern, b)
        ):
            issues.append(name)
    if words(a) != words(b):
        issues.append("content")
    if not b.strip() or b == a:
        issues.append("unchanged_or_empty")
    return "|".join(issues)


def run(phase):
    source = "main" if phase == "control" else phase
    d = (
        pd.read_csv(P / "sample.csv", keep_default_na=False)
        .query("phase==@source")
        .head(C[phase])
    )
    rows = []
    size = 10 if phase == "control" else C["batch"]
    for i in range(0, len(d), size):
        batch = d.iloc[i : i + size][["id", "title"]].to_dict("records")
        for x in request(batch):
            title = d.set_index("id").at[x["id"], "title"]
            for style in ["neutral", "engagement"]:
                rows.append(
                    dict(
                        id=x["id"],
                        original=title,
                        style=style,
                        rewrite=x[style],
                        flags=flags(title, x[style]),
                        human_review="pending",
                    )
                )
        pd.DataFrame(rows).to_csv(P / f"{phase}_audit.csv", index=False)


if __name__ == "__main__":
    phase = sys.argv[1]
    if phase == "pilot" or (
        phase == "control"
        and "--pilot-reviewed" in sys.argv
        and len(pd.read_csv(P / "pilot_audit.csv")) == 2 * C["pilot"]
    ):
        run(phase)
    else:
        sys.exit("Review pilot first")
