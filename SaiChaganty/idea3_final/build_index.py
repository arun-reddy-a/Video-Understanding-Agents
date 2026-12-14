"""Index every input the Idea 3 search needs, across Sanay's split Drive download.

Writes data/index.json: one entry per Video-MME long video (601-900) with its YouTube id, mp4 path,
native fps and frame count (ffprobe header), Karan's CLIP feature file, and one tree path per condition.
Paths are relative to the final_mmml folder so the index works from any machine that mounts it.
"""
import csv, glob, json, os, subprocess, sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # final_mmml
DRIVE = os.path.join(ROOT, 'sanay_drive')
FEATURES = os.path.join(ROOT, 'videomme_long_clip_1fps', 'features')


def rel(path):
    return os.path.relpath(path, ROOT)


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=avg_frame_rate,nb_frames,duration', '-of', 'json', path],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)['streams'][0]
    return float(Fraction(s['avg_frame_rate'])), int(s['nb_frames']), float(s['duration'])


def main():
    manifest = glob.glob(f'{DRIVE}/*/primary_videomme/videos/video_manifest.csv')[0]
    rows = list(csv.DictReader(open(manifest)))
    videos = {p.rsplit('/', 1)[1][:-4]: p for p in glob.glob(f'{DRIVE}/*/primary_videomme/videos/*.mp4')}
    trees = {}
    for p in glob.glob(f'{DRIVE}/*/primary_videomme/conditions/*/trees/*/*/*.json'):
        parts = p.split('/')
        condition, video_id = parts[-5], parts[-1][:-5]
        if video_id.isdigit():
            trees.setdefault(video_id, {})[condition] = rel(p)
    index = {}
    for n, row in enumerate(rows):
        vid, yt = row['video_id'], row['videoID']
        fps, nb_frames, duration = probe(videos[vid])
        index[vid] = {
            'youtube_id': yt, 'mp4': rel(videos[vid]), 'native_fps': fps, 'num_frames': nb_frames,
            'duration': duration, 'clip_features': rel(os.path.join(FEATURES, f'{yt}.npz')),
            'trees': dict(sorted(trees[vid].items())),
        }
        if n % 50 == 0:
            print(n, vid, fps, nb_frames, flush=True)
    os.makedirs(os.path.join(ROOT, 'idea3_final', 'data'), exist_ok=True)
    json.dump(index, open(os.path.join(ROOT, 'idea3_final', 'data', 'index.json'), 'w'), indent=1)
    conds = {c for v in index.values() for c in v['trees']}
    print('videos', len(index), 'conditions', sorted(conds),
          'all complete', all(len(v['trees']) == len(conds) for v in index.values()),
          'features present', all(os.path.exists(os.path.join(ROOT, v['clip_features'])) for v in index.values()))


if __name__ == '__main__':
    main()
