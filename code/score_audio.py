"""Score audio files with a released detector and write one row per 10.24 s window.

usage: python code/score_audio.py --detector B0 --weights weights/B0.safetensors --out scores.csv a.mp3 b.wav ...
       python code/score_audio.py --detector M0 --weights weights/M0.safetensors --out scores.csv --list files.txt

Columns: file, window, start (s), logit, padded (1 if the input was shorter than one window and reflect-padded).
Detectors: B0, B0', B0+0, C0, C0+0 (EAT-large) and M0 (MERT-v1-330M). Use a GPU for the bfloat16 path of the paper.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch  # noqa: E402
from detectors import DETECTORS, load_detector, score_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--detector', required=True, choices=list(DETECTORS))
    ap.add_argument('--weights', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--list', help='text file with one audio path per line')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('files', nargs='*')
    a = ap.parse_args()
    files = list(a.files)
    if a.list:
        files += [ln.strip() for ln in open(a.list) if ln.strip()]
    if not files:
        ap.error('no audio files given')
    det = load_detector(a.detector, a.weights, a.device)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['file', 'window', 'start', 'logit', 'padded'])
        w.writeheader()
        for p in files:
            rows = score_file(det, p)
            if not rows:
                print(f'skipped (shorter than 0.5 s or unreadable): {p}', file=sys.stderr)
            for r in rows:
                w.writerow(dict(file=p, **r))
    print(f'{len(files)} files -> {a.out}')


if __name__ == '__main__':
    main()
