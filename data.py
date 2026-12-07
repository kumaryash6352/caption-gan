import json
from pathlib import Path


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def load_cartoons(data_dir, split):
    return {
        row["contest_number"]: row
        for row in read_jsonl(Path(data_dir) / "cartoons.jsonl")
        if row["split"] == split
    }


def load_ranked_captions(data_dir, split, rank_limit=None):
    """Load captions in contest and rank order, keeping ranks below rank_limit."""
    from pyarrow.parquet import read_table

    filters = [("split", "=", split)]
    if rank_limit is not None:
        filters.append(("rank", "<", rank_limit))
    captions = read_table(
        Path(data_dir) / "captions.parquet",
        columns=["contest_number", "rank", "caption"],
        filters=filters,
    )
    return captions.sort_by([("contest_number", "ascending"), ("rank", "ascending")]).to_pylist()


def describe(cartoon):
    return (
        f"scene: {cartoon['location']}\n"
        f"description: {cartoon['canny']}\n"
        f"uncanny description: {cartoon['uncanny']}\n"
        f"entities: {', '.join(cartoon['entities'])}"
    )
