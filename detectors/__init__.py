"""Fine-tuned AI-music detectors of the paper: B0, B0', B0+0, C0 and C0+0 (EAT-large) and M0 (MERT-v1-330M).

Each detector maps a 10.24 s window of 16 kHz mono audio to one logit; a higher logit means more likely AI-generated.
Windowing follows the paper: 10.24 s windows with a 5 s hop, at most 12 per file spread evenly over long files, inputs
shorter than one window reflect-padded, and every window scaled to a standard deviation of 0.1 before the model.

    from detectors import load_detector, score_file
    det = load_detector('B0', 'weights/B0.safetensors', device='cuda')
    rows = score_file(det, 'song.mp3')   # [{'window': 0, 'start': 0.0, 'logit': ...}, ...]

Thresholds are not part of the weights. Calibrate them on human music as described in the paper.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

HERE = Path(__file__).resolve().parent
SR = 16000
T_FRAMES = 1024
CROP = int(T_FRAMES * 0.01 * SR) + 400  # 164,240 samples = 10.265 s, of which 10.24 s are used
HOP = 5 * SR
MAX_WINDOWS = 12

DETECTORS = {  # name -> backbone
    'B0': 'eat', "B0'": 'eat', 'B0+0': 'eat', 'C0': 'eat', 'C0+0': 'eat', 'M0': 'mert330',
}
FILE_NAMES = {'B0': 'B0', "B0'": 'B0prime', 'B0+0': 'B0plus0', 'C0': 'C0', 'C0+0': 'C0plus0', 'M0': 'M0'}


# ----------------------------------------------------------------------------- EAT detectors
EAT_MEAN, EAT_STD = -4.268, 4.569


def eat_fbank(wav):
    """(B, N) 16 kHz waveforms -> (B, 1, 1024, 128) normalized Kaldi log-mel filterbanks, as in EAT."""
    out = []
    for w in wav:
        w = w - w.mean()
        m = torchaudio.compliance.kaldi.fbank(w.unsqueeze(0), htk_compat=True, sample_frequency=SR, use_energy=False,
                                              window_type='hanning', num_mel_bins=128, dither=0.0, frame_shift=10)
        if m.shape[0] < T_FRAMES:
            m = F.pad(m, (0, 0, 0, T_FRAMES - m.shape[0]))
        out.append(m[:T_FRAMES])
    return ((torch.stack(out) - EAT_MEAN) / (EAT_STD * 2)).unsqueeze(1)


class EATDetector(nn.Module):
    """EAT-large backbone, attention pooling over patch tokens, and a linear head on [CLS; pooled]."""

    def __init__(self):
        super().__init__()
        from .eat_pkg.configuration_eat import EATConfig
        from .eat_pkg.eat_model import EAT
        cfg = json.loads((HERE / 'eat_config.json').read_text())
        cfg = EATConfig(**{k: v for k, v in cfg.items()
                           if k not in ('architectures', 'auto_map', 'model_type', 'torch_dtype', 'transformers_version')})
        self.backbone = EAT(cfg)
        d = cfg.embed_dim
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.1), nn.Linear(2 * d, 1))

    def forward(self, wav16k):
        x = self.backbone.extract_features(eat_fbank(wav16k))
        cls, tok = x[:, 0], x[:, 1:]
        w = torch.softmax(self.attn(tok), dim=1)
        return self.head(torch.cat([cls, (w * tok).sum(1)], -1)).squeeze(-1)


# ----------------------------------------------------------------------------- MERT detector
class MERTDetector(nn.Module):
    """MERT-v1-330M (HubertModel-compatible) at 24 kHz, mean of the last 4 layer outputs, attention and mean pooling,
    and a linear head. The layer outputs are captured with forward hooks so the result does not depend on how a
    transformers version defines output_hidden_states."""

    def __init__(self, n_layers_avg=4):
        super().__init__()
        import inspect
        from transformers import HubertConfig, HubertModel
        c = json.loads((HERE / 'mert330_config.json').read_text())
        sig = inspect.signature(HubertConfig.__init__).parameters
        cfg = HubertConfig(**{k: v for k, v in c.items() if k in sig})
        cfg.layerdrop, cfg.mask_time_prob, cfg.mask_feature_prob, cfg.apply_spec_augment = 0.0, 0.0, 0.0, False
        self.backbone = HubertModel(cfg)
        self.sr = 24000
        self.n_layers_avg = n_layers_avg
        d = cfg.hidden_size
        self._cap = []
        for lyr in list(self.backbone.encoder.layers)[-n_layers_avg:-1]:
            lyr.register_forward_hook(lambda m, i, o: self._cap.append(o[0] if isinstance(o, tuple) else o))
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(0.1), nn.Linear(2 * d, 1))

    def tokens(self, wav16k):
        self._cap = []
        x = torchaudio.functional.resample(wav16k.float(), SR, self.sr)
        last = self.backbone(x).last_hidden_state
        cap, self._cap = self._cap[-(self.n_layers_avg - 1):], []
        assert len(cap) == self.n_layers_avg - 1, len(cap)
        return (torch.stack(cap).sum(0) + last) / self.n_layers_avg

    def forward(self, wav16k):
        tok = self.tokens(wav16k)
        w = torch.softmax(self.attn(tok).float(), dim=1).to(tok.dtype)
        return self.head(torch.cat([(w * tok).sum(1), tok.mean(1)], -1)).squeeze(-1)


# ----------------------------------------------------------------------------- loading and scoring
def load_detector(name, weights, device='cpu'):
    """Build detector `name` (B0, B0', B0+0, C0, C0+0 or M0) and load its .safetensors weights (strict)."""
    from safetensors.torch import load_file
    if name not in DETECTORS:
        raise ValueError(f'unknown detector {name!r}; choose from {list(DETECTORS)}')
    m = EATDetector() if DETECTORS[name] == 'eat' else MERTDetector()
    m.load_state_dict(load_file(str(weights)), strict=True)
    return m.to(device).eval()


def load_audio(path):
    """16 kHz mono float32, decoded as in the paper (librosa.load)."""
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    return y.astype(np.float32)


def reflect_pad(y, n=CROP):
    """Inputs shorter than one window: y, reversed y, y, ... cut to one window."""
    if len(y) >= n:
        return y
    z = y
    while len(z) < n:
        z = np.concatenate([z, z[::-1]])
    return z[:n]


def window_starts(n_samples, crop=CROP, hop=HOP, cap=MAX_WINDOWS):
    """Window starts with a 5 s hop and the last window aligned to the end; at most 12, spread evenly."""
    if n_samples <= crop:
        return [0]
    last = n_samples - crop
    starts = list(range(0, last + 1, hop))
    if starts[-1] != last:
        starts.append(last)
    if len(starts) > cap:
        starts = [int(round(x)) for x in np.linspace(0, last, cap)]
    return starts


@torch.inference_mode()
def window_logits(model, y, batch=16):
    """Logits of the windows of one 16 kHz mono waveform. Returns (starts in seconds, logits, padded flag).
    On CUDA the model runs under bfloat16 autocast, as for the paper's scores; on CPU it runs in float32."""
    padded = len(y) < CROP
    y = reflect_pad(y)
    starts = window_starts(len(y))
    ch = np.stack([y[s:s + CROP] for s in starts])
    ch = ch / np.maximum(ch.std(axis=1, keepdims=True), 1e-6) * 0.1
    x = torch.from_numpy(ch.astype(np.float32))
    dev = next(model.parameters()).device
    outs = []
    for i in range(0, len(x), batch):
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            outs.append(model(x[i:i + batch].to(dev)).float().cpu())
    return [s / SR for s in starts], torch.cat(outs).numpy().ravel(), padded


def score_file(model, path):
    """Window rows for one audio file; files shorter than 0.5 s are skipped (empty list), as in the paper."""
    y = load_audio(path)
    if len(y) < SR // 2:
        return []
    starts, lg, padded = window_logits(model, y)
    return [dict(window=j, start=round(s, 6), logit=float(v), padded=int(padded)) for j, (s, v) in enumerate(zip(starts, lg))]
