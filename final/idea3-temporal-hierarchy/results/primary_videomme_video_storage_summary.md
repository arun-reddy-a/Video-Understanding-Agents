# Video-MME source-video storage summary

Completed 30 November 2026 using a Google Colab CPU runtime.

- Destination: `primary_videomme/videos/` inside the shared Drive handoff.
- Frozen Video-MME long videos: 300/300 copied.
- Naming: `<video_id>.mp4` (`601.mp4` through `900.mp4`).
- Total stored size: 75.64 GiB.
- Failed copies: 0.
- Missing archive entries: 0.
- Manifest rows: 300 unique video IDs and 300 unique SHA-256 checksums.
- Final gate: `video_storage_summary.json` reported `ready: true`.

The folder includes `video_manifest.csv`, `video_storage_progress.json`, and
`video_storage_summary.json`. The manifest maps each stored filename to its
official Video-MME asset ID and records its byte size and SHA-256 checksum.
