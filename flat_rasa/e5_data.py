"""Read-only E5 dataset. No text or code changes during validation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .e5_gaps import guidance
from .e5_plan import ARMS, DATA, MODEL
from .phone_guide import pack

ROOT = Path("artifacts/syspin-e5/fresh")


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    with f.open("rb") as inp:
        return hashlib.file_digest(inp, "sha256").hexdigest()


class Dataset:
    def __init__(self, folder=ROOT, device="cpu", arm="e5-base"):
        self.arm = arm
        spec = ARMS[arm]
        self.root = Path(folder)
        self.audit = read(self.root / "audit.json")
        files = self.audit["files"]
        for name in (
            "source.json",
            "filtered-split.json",
            "inventory-e5.json",
            spec["targets"],
            "codes-verified.json",
            "panel-ids.json",
        ):
            if digest(self.root / name) != files[name]:
                raise ValueError("Changed " + name)
        src = read(self.root / "source.json")
        self.vocab = read(self.root / "inventory-e5.json")
        self.split = read(self.root / "filtered-split.json")
        if (
            src["vocab"] != self.vocab
            or self.split["source"] != files["source.json"]
            or "parent" in src
            or src["initialization"] != "fresh"
        ):
            raise ValueError("Inconsistent parent or data")
        self.rows = {r["clip_id"]: r for r in src["rows"]}
        sets = [set(self.split[k]) for k in ("train", "validation", "test")]
        if (
            any(len(self.split[k]) != DATA[k] for k in ("train", "validation", "test"))
            or len(set.union(*sets)) != 11768
            or set(self.rows) != sets[0] | sets[1]
        ):
            raise ValueError("Split error")
        self.items = {}
        self.guides = {}
        with np.load(self.root / spec["targets"], allow_pickle=False) as z:
            if set(z.files) != set(self.rows):
                raise ValueError("Wrong audio IDs")
            for k, r in self.rows.items():
                x = torch.tensor(r["phone_ids"], dtype=torch.long)
                y = torch.from_numpy(z[k]).long()
                g = guidance(r)
                if (
                    r["split"] != ("train" if k in sets[0] else "validation")
                    or y.shape != ((r["samples"] + 1919) // 1920, spec["books"])
                    or g.shape != (len(y), len(x))
                    or r["style_id"] != 0
                    or r["speaker_id"] != 0
                ):
                    raise ValueError("Invalid training example " + k)
                self.items[k] = (x, y.to(device))
                self.guides[k] = g
        self.names = {
            s: sorted(self.split[s], key=lambda k: len(self.items[k][1])) for s in ("train", "validation")
        }

    def batch(self, keys, training=False):
        xx = []
        yy = []
        gg = {}
        qq = []
        for k in keys:
            x, y = self.items[k]
            g = self.guides[k]
            q = self.rows[k]["sentence_type"]
            if training:
                if self.rows[k]["split"] != "train":
                    raise ValueError("Data leakage")
                x, g, q = augment(x, g, q)
            xx.append(x)
            yy.append(y)
            gg[k] = g
            qq.append(q)
        device = yy[0].device
        return (
            pad_sequence(xx, batch_first=True).to(device),
            pad_sequence(yy, batch_first=True, padding_value=-100),
            pack(gg, keys, device),
            torch.tensor(qq, device=device),
        )


def augment(x, g, q):
    keep = x.ne(81) | (torch.rand(len(x)) >= MODEL["comma_dropout"])
    return x[keep], g[:, keep], 0 if torch.rand(()).item() < MODEL["sentence_dropout"] else q
