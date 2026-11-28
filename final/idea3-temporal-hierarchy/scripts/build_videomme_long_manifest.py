"""Build the frozen 300-video Video-MME long manifest from pinned metadata."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

HF_REPO = "lmms-eval/Video-MME"
HF_REVISION = "ead1408"
HF_METADATA_FILE = "videomme/test-00000-of-00001.parquet"
FIELDS = ["video_id", "videoID", "duration", "domain", "sub_category", "url"]


def long_records(table) -> list[dict[str, str]]:
    # The official parquet has one row per question (three rows per video).
    # Collapse those question rows here so the frozen index is one row per
    # source video, while rejecting inconsistent metadata for the same ID.
    rows_by_id: dict[str, dict[str, str]] = {}
    for _, item in table.iterrows():
        if str(item["duration"]).lower() != "long":
            continue
        asset = str(item["videoID"])
        record = {
            "video_id": str(item["video_id"]).zfill(3),
            "videoID": asset,
            "duration": "long",
            "domain": str(item.get("domain", "")),
            "sub_category": str(item.get("sub_category", "")),
            "url": str(item.get("url", f"https://www.youtube.com/watch?v={asset}")),
        }
        previous = rows_by_id.setdefault(record["video_id"], record)
        if previous != record:
            raise ValueError(f"Inconsistent metadata for video_id {record['video_id']}")
    return sorted(rows_by_id.values(), key=lambda row: row["video_id"])


def write_manifest(records: list[dict[str, str]], output: str | Path,
                   expected_count: int = 300) -> Path:
    if len(records) != expected_count:
        raise ValueError(f"Expected {expected_count} long videos, found {len(records)}")
    if len({row["video_id"] for row in records}) != len(records):
        raise ValueError("Duplicate video_id in long split")
    if len({row["videoID"] for row in records}) != len(records):
        raise ValueError("Duplicate videoID in long split")
    path = Path(output); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader(); writer.writerows(records)
    return path


def build_manifest(output: str | Path) -> Path:
    from huggingface_hub import hf_hub_download
    import pandas as pd
    metadata = hf_hub_download(
        repo_id=HF_REPO, repo_type="dataset", revision=HF_REVISION,
        filename=HF_METADATA_FILE,
    )
    return write_manifest(long_records(pd.read_parquet(metadata)), output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = build_manifest(args.output)
    print(f"Wrote frozen Video-MME long manifest: {result}")


if __name__ == "__main__":
    main()
