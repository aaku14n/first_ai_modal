"""Training-only forced alignment on local paired signals. No pretrained model or saved weights."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

ROOT = Path("artifacts/live/character-align-110")
DATA = Path("inputs/neutral-memory-110-24k")


def path_for(logp, symbols, *, raw=False):
    # CTC trellis: blanks alternate with ordered transcript labels.
    labels = np.zeros(2 * len(symbols) + 1, dtype=np.int64)
    labels[1::2] = symbols
    skip = (labels != 0) & (labels != np.roll(labels, 2))
    skip[:2] = False
    v = np.full(len(labels), -np.inf)
    v[0] = 0.0
    links = np.empty((len(logp), len(labels)), np.int8)
    for t, row in enumerate(logp):
        choices = np.stack(
            [v, np.pad(v[:-1], (1, 0), constant_values=-np.inf), np.where(skip, np.roll(v, 2), -np.inf)]
        )
        links[t] = choices.argmax(0)
        v = choices.max(0) + row[labels]
    j = len(v) - 1 - int(v[-2] > v[-1])
    assert np.isfinite(v[j])
    p = []
    for t in reversed(range(len(logp))):
        p.append(j)
        j -= int(links[t, j])
    p = np.array(p[::-1])
    assert j == 0 and (np.diff(p) >= 0).all()
    spans = [np.flatnonzero(p == i) for i in range(1, len(labels), 2)]
    assert all(len(ix) for ix in spans)
    if raw:
        return [(int(ix[0]),int(ix[-1])+1) for ix in spans]
    centers = np.array([np.mean(ix) * 2 for ix in spans])
    matched = np.array([np.exp(logp[ix, y]).max() for ix, y in zip(spans, symbols, strict=True)])
    return centers, matched


def main():
    torch.set_num_threads(3)
    torch.manual_seed(314159)
    rng = random.Random(314159)
    rows = json.loads((DATA / "manifest.json").read_text())
    assert len(rows) == 110
    chars = {c: i + 1 for i, c in enumerate(sorted(set("".join(x["text"] for x in rows))))}
    spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=24000, n_fft=1024, hop_length=240, win_length=720, n_mels=64, f_min=40, f_max=10000
    )
    seq = []
    for r in rows:
        file = DATA / r["audio"]
        assert hashlib.sha256(file.read_bytes()).hexdigest() == r["audio_sha256"]
        audio, sr = sf.read(file, dtype="float32")
        assert sr == 24000
        x = spec(torch.from_numpy(audio)).T.clamp_min(1e-6).log()
        x = (x - x.mean(0)) / (x.std(0) + 0.1)
        y = torch.tensor([chars[c] for c in r["text"]])
        seq.append((x, y))
    net = nn.Sequential(
        nn.Conv1d(64, 96, 5, 2, 2),
        nn.BatchNorm1d(96),
        nn.GELU(),
        nn.Conv1d(96, 128, 5, padding=2),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Conv1d(128, 128, 5, padding=2),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Conv1d(128, 128, 3, padding=1),
        nn.BatchNorm1d(128),
        nn.GELU(),
        nn.Conv1d(128, len(chars) + 1, 1),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(1, 51):
        order = list(range(len(rows)))
        rng.shuffle(order)
        losses = []
        for j in range(0, len(order), 6):
            xs, ys = zip(*(seq[i] for i in order[j : j + 6]), strict=True)
            xb = nn.utils.rnn.pad_sequence(xs, batch_first=True).transpose(1, 2)
            logp = net(xb).permute(2, 0, 1).log_softmax(-1)
            loss = F.ctc_loss(logp, torch.cat(ys), [(len(x) + 1) // 2 for x in xs], [len(y) for y in ys])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            losses.append(loss.item())
        if epoch % 5 == 0 or epoch == 1:
            print("Alignment", epoch, round(np.mean(losses), 4), flush=True)
        if epoch >= 20 and np.mean(losses) < 0.035:
            break
    out = []
    net.eval()
    with torch.no_grad():
        for r, (x, y) in zip(rows, seq, strict=True):
            logp = net(x.T.unsqueeze(0))[0].T.log_softmax(-1).numpy()
            centers, quality = path_for(logp, y.numpy())
            edges = np.r_[0, (centers[:-1] + centers[1:] + 1) * 0.5, len(x)]
            durations = np.diff(edges)
            assert len(durations) == len(y) and durations.min() > 0 and durations.sum() == len(x)
            out.append(
                dict(
                    clip=r["clip_id"],
                    text=r["text"],
                    audio_sha256=r["audio_sha256"],
                    durations=durations.tolist(),
                    frames=len(x),
                    peak_prob=quality.tolist(),
                )
            )
    ROOT.mkdir(exist_ok=True)
    tmp = ROOT / "durations.tmp"
    tmp.write_text(json.dumps(out, ensure_ascii=False))
    tmp.replace(ROOT / "durations.json")
    print("Aligned", len(out), sum(len(x["durations"]) for x in out))


if __name__ == "__main__":
    main()
