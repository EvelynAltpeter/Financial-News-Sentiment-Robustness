"""Create a reviewer-owned, unscored worksheet. Never overwrite annotations."""

from prepare import P, pd, C
from analysis import OUT


def export(phase):
    checked = pd.read_csv(P / f"{phase}_checked.csv", keep_default_na=False)
    n = C[phase]
    if checked.id.nunique() != n:
        raise ValueError("Finish generation before creating the review copy")
    rows = (
        checked.drop_duplicates("id")
        .set_index("id")[
            [
                "Date",
                "Stock_symbol",
                "Url",
                "Publisher",
                "topic",
                "original",
                "included",
            ]
        ]
        .copy()
    )
    for style in ["neutral", "engagement"]:
        edits = checked[checked["style"] == style].set_index("id")
        rows[style] = edits.rewrite
        rows[f"{style}_flags"] = edits["flags"]
        if phase == "paraphrase":
            rows[f"{style}_selected_attempt"] = edits.stage
            for attempt in ["first", "second", "third"]:
                if not (P / f"{attempt}_assessment.csv").exists():
                    continue
                versions = pd.read_csv(
                    P / f"{attempt}_assessment.csv", keep_default_na=False
                )
                version = versions[versions["style"] == style].set_index("id")
                rows[f"{style}_{attempt}"] = version.rewrite
                rows[f"{style}_{attempt}_flags"] = version["flags"]
        rows[f"{style}_human_verdict"] = "pending"
    rows["reviewer_notes"] = ""
    path = P / f"{phase}_review.csv"
    if not path.exists():
        rows.to_csv(path, mode="x", encoding="utf-8-sig")
    if phase == "paraphrase":
        return
    counts = checked.assign(reason=checked["flags"].str.split("|")).explode("reason")
    counts = counts[counts.reason.ne("")].groupby("reason").id.nunique()
    counts.loc["included"] = rows.included.sum()
    counts.loc["excluded"] = n - rows.included.sum()
    counts.rename("headlines").to_csv(OUT / phase / "screening.csv")


if __name__ == "__main__":
    import sys

    export(sys.argv[1])
