# Detector Failure or Evaluation Artifact? Diagnosing False Positives in AI-Generated Music Detection

Myoungseok Song, Jinkwon Lee, Youn Jun Seong, Minjoo Kim, Sehyeon Park and Hayoung Oh.
Sungkyunkwan University. ACM/SIGAPP Symposium on Applied Computing (SAC 2027).

Code, item lists, per-window detector scores and detector weights that reproduce the tables and figures of the paper.

## Layout

```
code/       aggregation, figure and scoring scripts
detectors/  model code for the released weights
lists/      item lists, cluster and split assignments of the public cohorts
scores/     per-window detector scores
results/    result tables
```

## Reproducing the tables

```
pip install -r requirements.txt
bash run_all.sh            # B=200 B2=200 bash run_all.sh for a quick run
```

## Detector weights

The weights of the six fine-tuned detectors trained only on public data are attached to the
[v1.1.0 release](https://github.com/MyoungSeok-Song/fpr-calibration-audit/releases/tag/v1.1.0).
Their SHA-256 checksums are in `SHA256SUMS`.

| Detector | File | Backbone |
|---|---|---|
| B0 | `B0.safetensors` | EAT-large |
| B0' | `B0prime.safetensors` | EAT-large |
| B0+0 | `B0plus0.safetensors` | EAT-large |
| C0 | `C0.safetensors` | EAT-large |
| C0+0 | `C0plus0.safetensors` | EAT-large |
| M0 | `M0.safetensors` | MERT-v1-330M |

```
pip install -r requirements-detectors.txt
python code/score_audio.py --detector B0 --weights weights/B0.safetensors --out scores.csv song.mp3
```

Each detector returns one logit per 10.24 s window of 16 kHz mono audio, and a higher logit means more likely AI-generated.
Windows follow the paper: a 5 s hop, at most 12 per file, reflect padding for shorter inputs and per-window scaling to a
standard deviation of 0.1. No threshold is included. Calibrate it on human music that shares neither platform nor
artists with the training data, as in Section 3 of the paper. On a GPU, `score_audio.py` reproduces the window logits in
`scores/windows` exactly for the EAT detectors and within bfloat16 rounding, at most 0.03, for M0.

The weights are released for non-commercial research use only, under CC BY-NC 4.0, and their use must also follow the
licenses of the training data listed in the paper and of the pretrained encoders, EAT (MIT) and MERT (CC BY-NC 4.0).
`detectors/eat_pkg` is adapted from EAT under the MIT License.

## Notes

- Audio is not redistributed. All cohorts come from public datasets; item IDs follow each dataset's own layout.
- C1 is not released.
