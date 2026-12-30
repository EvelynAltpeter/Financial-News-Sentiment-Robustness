"""Verify exact cached requests without permitting a Groq network call."""

from unittest.mock import patch
from pathlib import Path
import sys
import tempfile

import consistency
import paraphrase
from prepare import P, pd


def replay():
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        for name in ("sample.csv", "control_checked.csv"):
            (temp / name).write_bytes((P / name).read_bytes())
        # The request function reads the private cache. Rebuild derived CSVs
        # separately so existing audit files cannot be overwritten.
        with patch(
            "requests.post", side_effect=AssertionError("Missing cached request")
        ), patch.object(paraphrase, "P", temp), patch.object(
            consistency, "P", temp
        ), patch.object(
            sys, "argv", ["consistency.py", "--last-pass"]
        ):
            paraphrase.generate("paraphrase", paraphrase.FINAL)
            consistency.run()
        for name in (
            "paraphrase_edits.csv",
            "paraphrase_checked.csv",
            "first_assessment.csv",
            "second_assessment.csv",
            "third_assessment.csv",
        ):
            pd.testing.assert_frame_equal(
                pd.read_csv(temp / name), pd.read_csv(P / name)
            )
        print("Cached paraphrases and all screening decisions reproduced offline")


if __name__ == "__main__":
    replay()
