"""Fetch public artifacts and verify against the original run."""

from prepare import P, hashlib
import requests


def fetch():
    for line in open("checksums.txt"):
        digest, name = line.split()
        path = P.parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            if path.name == "news":
                repo = "datasets/benstaf/FNSPID-nasdaq-100-post2019-1newsperrow"
                rev = "fd457e063a9476cd2f8d5469d5e519f8ba6334ce"
                file = "data/train-00000-of-00001.parquet"
            else:
                repo = "ProsusAI/finbert"
                rev = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
                file = path.name
            for ref in (rev, "main"):
                with requests.get(
                    f"https://huggingface.co/{repo}/resolve/{ref}/{file}",
                    stream=True,
                    timeout=120,
                ) as r:
                    if not r.ok:
                        continue
                    tmp = path.with_suffix(".part")
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(1048576):
                            out.write(chunk)
                    if hashlib.sha256(tmp.read_bytes()).hexdigest() == digest:
                        tmp.replace(path)
                        break
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or changed artifact {path}")


if __name__ == "__main__":
    fetch()
