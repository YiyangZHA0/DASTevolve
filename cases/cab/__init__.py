from pathlib import Path


def reference_path(*parts: str) -> Path:
    """Use the curated inputs shipped with this revision by default."""
    return Path(__file__).parent.joinpath("inputs", *parts)
