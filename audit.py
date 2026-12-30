"""Freeze automated QC separately from any subsequent reviewer decisions."""

import re
import sys
from prepare import pd, P
from rewrite import flags

SCREEN = r"(?i)^\d+ |^buy |\ba (?:solid )?buy\b|earnings report for|week ahead|earnings calendar|merger arbitrage analysis|\b(?:bargain|bargains|winners|to own|to avoid|to consider|to add|to sell now|to pick|to profit|to play|stock picks|time to|smart bet|bull case|palooza)\b"


def check(row):
    a, b = row.original, row.rewrite
    issues = flags(a, b).split("|")
    if re.search(SCREEN, a):
        issues.append("source_screen")
    if re.findall(r"[%$€£~+&<>/]", a) != re.findall(r"[%$€£~+&<>/]", b):
        issues.append("symbols")
    if not b.endswith("!" if row.style == "engagement" else "."):
        issues.append("style")
    if a.count("(") != a.count(")"):
        issues.append("incomplete")
    return "|".join(filter(None, issues))


def audit(phase):
    raw = pd.read_csv(P / f"{phase}_audit.csv", keep_default_na=False)
    source = "main" if phase == "control" else phase
    meta = pd.read_csv(P / "sample.csv", keep_default_na=False).query("phase==@source")
    d = raw.merge(meta, on="id", validate="many_to_one")
    if (
        len(d) != len(raw)
        or not d.title.eq(d.original).all()
        or d.duplicated(["id", "style"]).any()
        or not d.groupby("id")["style"].agg(set).eq({"neutral", "engagement"}).all()
    ):
        raise ValueError("Invalid source or pairing")
    d["flags"] = d.apply(check, axis=1)
    d["included"] = d["flags"].eq("").groupby(d.id).transform("all")
    d["generation_phase"] = phase
    d.to_csv(P / f"{phase}_checked.csv", index=False)
    print(len(d) // 2, "pairs, included", d.included.sum() // 2)
    print(d["flags"].value_counts())


if __name__ == "__main__":
    audit(sys.argv[1])
