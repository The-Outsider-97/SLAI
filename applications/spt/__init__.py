"""Local visual editor and presenter for SLAI Presentation files."""

from pathlib import Path

from src.utils.spt import SPTDocument


def design_review():
    return SPTDocument.open(
        Path(__file__).with_name("examples") / "courtyard-review.spt", mode="write"
    )
