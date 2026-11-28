import csv
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_videomme_long_manifest import long_records, write_manifest


def test_long_records_filters_and_sorts():
    table = pd.DataFrame([
        {"video_id": 12, "videoID": "b", "duration": "short", "domain": "d", "sub_category": "s", "url": "u"},
        {"video_id": 9, "videoID": "a", "duration": "long", "domain": "d", "sub_category": "s", "url": "u"},
        {"video_id": 9, "videoID": "a", "duration": "long", "domain": "d", "sub_category": "s", "url": "u"},
        {"video_id": 10, "videoID": "c", "duration": "LONG", "domain": "d", "sub_category": "s", "url": "u"},
    ])
    rows = long_records(table)
    assert [row["video_id"] for row in rows] == ["009", "010"]
    assert all(row["duration"] == "long" for row in rows)


def test_long_records_rejects_inconsistent_question_rows():
    table = pd.DataFrame([
        {"video_id": 9, "videoID": "a", "duration": "long", "url": "u"},
        {"video_id": 9, "videoID": "different", "duration": "long", "url": "u"},
    ])
    with pytest.raises(ValueError, match="Inconsistent metadata"):
        long_records(table)


def test_write_manifest_checks_count_and_uniqueness(tmp_path):
    row = {"video_id": "001", "videoID": "asset", "duration": "long",
           "domain": "d", "sub_category": "s", "url": "u"}
    output = write_manifest([row], tmp_path / "long.csv", expected_count=1)
    with output.open(newline="", encoding="utf-8") as handle:
        assert list(csv.DictReader(handle))[0]["videoID"] == "asset"
    with pytest.raises(ValueError):
        write_manifest([row], tmp_path / "bad.csv", expected_count=2)
