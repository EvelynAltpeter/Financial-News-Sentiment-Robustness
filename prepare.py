import hashlib, json, pathlib, re
import pandas as pd

P = pathlib.Path("private")
C = json.load(open("config.json"))
topics = dict(
    earnings="earnings|EPS|revenue|profit|sales",
    ratings="target|rating|upgrades?|downgrades?",
    deals="acquire|acquisition|deal|contract|merger|partnership",
    operations="launch|approv|announce|plans|expands|invests|cuts|raises",
    market="falls|drops|rises|gains|jumps|slides|climbs|surges",
)
exclude = r"\.\.|…|\?|!|\b(?:buy now|top|best|should|why|how|you|your|my|these|hot|watch|picks|stocks to|quantitative|sponsored|alert|free|must|worth|here|and|to|for|of|in|on|at|with|the|a)$|\b(?:buy now|top|best|should|why|how|you|your|my|these|hot|watch|picks|stocks to|quantitative|sponsored|alert|free|must|worth|here|preview|recap|roundup|movers|investor reminder|Validea|transcript|options trading|conference call|ex-dividend|holdings of|biggest|daily|week in review|guess|what|which|earnings call|strategy|scheduled|changes for|to know|reasons|investor day|webcast|ET|stock report)\b|[^\w%.)]$"


def sample(d):
    d = d.fillna("").copy()
    d["title"] = d.Article_title.str.split().str.join(" ")
    d["day"] = d.Date.str[:10]
    d["publisher"] = d.Publisher.str.strip().replace("", "unknown")
    d["host"] = d.Url.str.extract(r"https?://([^/]+)/")
    d["topic"] = d.title.map(
        lambda s: next((k for k, v in topics.items() if re.search(v, s, re.I)), None)
    )
    d["id"] = d.title.map(
        lambda s: hashlib.sha256(re.sub(r"\W", "", s.lower()).encode()).hexdigest()[:16]
    )
    d = (
        d[
            d.day.between("2019-01-01", "2021-12-31")
            & d.title.str.len().between(40, 135)
            & ~d.title.str.contains(exclude, case=False)
            & d.Stock_symbol.ne("")
        ]
        .dropna()
        .drop_duplicates("id")
        .drop_duplicates("Url")
    )
    print("eligible", len(d))
    keep = []
    from collections import Counter

    counts = Counter()
    for r in d.sample(frac=1, random_state=C["seed"]).itertuples():
        keys = [r.day, r.Stock_symbol, r.topic, r.publisher, r.day[:4]]
        if all(
            counts[k] < cap
            for k, cap in zip(
                keys, [2, 16, 215, 350 if r.publisher == "unknown" else 120, 260]
            )
        ):
            counts.update(keys)
            keep.append(r.Index)
        if len(keep) == C["sample"] + C["pilot"]:
            break
    if len(keep) != C["sample"] + C["pilot"]:
        raise ValueError("Insufficient eligible rows")
    return d.loc[keep].sample(frac=1, random_state=42)


if __name__ == "__main__":
    d = sample(
        pd.read_parquet(
            P / "news",
            columns=["Date", "Article_title", "Stock_symbol", "Url", "Publisher"],
        )
    )
    d["phase"] = ["pilot"] * C["pilot"] + ["main"] * C["sample"]
    d.to_csv(P / "sample.csv", index=False)
    print(*d.title.head(25), sep="\n")
