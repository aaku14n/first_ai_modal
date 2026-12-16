"""Approved E4 snapshot, independent of the full audit and all E3 files."""

from pathlib import Path
import csv
from collections import Counter
import numpy as np
import torch
from .e4_expand import RUN as D
from .e4_plan import SETTINGS
from .syspin import read, write, sha
from .e4_gaps import guidance
from .e4_quality import table

B = D / "batch1"
Q = D / "start-review"


def build():
    B.mkdir(exist_ok=True)
    (B / "gap-review").mkdir(exist_ok=True)
    pick = read(Q / "proposed-split.json")
    old = read(D / "filtered-split.json")
    selected = set(pick["train"])
    val = set(pick["validation"])
    hold = set(pick["hold"])
    assert len(selected) == 4535 and len(val) == 120 and len(hold) == 445
    assert selected.isdisjoint(hold) and selected | hold == set(old["train"])
    assert pick["validation"] == old["validation"] and pick["test"] == old["test"] and len(old["test"]) == 20
    assert not (selected & val or (val | selected) & set(old["test"]))
    panel = pick["panel"]
    assert len(set(panel)) == 20 and set(panel[15:]) <= selected
    assert panel[:15] == read(D.parent / "validation/panel-ids.json")[:15]
    with (Q / "after.csv").open(encoding="utf-8-sig") as f:
        times = {r["clip_id"]: float(r["sustained_onset_ms"]) for r in csv.DictReader(f)}
    assert all(times[k] <= 150 for k in selected) and all(times[k] > 150 for k in hold)
    src = read(D / "source.json")
    ann = read(D / "sentence-ctc.json")
    gaps = read(D / "gap-review/gaps.json")
    changes = read(Q / "changes.json")
    assert changes["gap_sha"] == sha(D / "gap-review/gaps.json")
    assert changes["source"] == ann["source"] == sha(D / "source.json") == gaps["source"]
    assert changes["alignment"] == gaps["alignment"] == sha(D / "sentence-ctc.json")
    edits = changes["changes"]
    assert len(edits) == 293 and set(edits) <= selected
    src["rows"] = [r for r in src["rows"] if r["clip_id"] in selected | val]
    ann["rows"] = [r for r in ann["rows"] if r["clip_id"] in selected]
    assert len(src["rows"]) == 4655 and len(ann["rows"]) == 4535
    for r in src["rows"] + ann["rows"]:
        k = r["clip_id"]
        if k in edits:
            e = edits[k]
            assert (
                r["audio_sha256"] == e["prior_audio_sha256"]
                and r["samples"] - e["cut_samples"] == e["samples"]
            )
            if "ctc_ends_samples" in r:
                assert [v - e["cut_samples"] for v in r["ctc_ends_samples"]] == e["ctc_ends_samples"]
                r["ctc_ends_samples"] = e["ctc_ends_samples"]
            r.update({name: e[name] for name in ("samples", "audio", "audio_sha256", "cut_samples")})
        r["audio"] = str(Path(r["audio"]).resolve().relative_to(Path.cwd()))
        assert sha(Path(r["audio"])) == r["audio_sha256"]
    train = [r for r in src["rows"] if r["split"] == "train"]
    assert {r["clip_id"] for r in train} == selected
    assert len({r["audio_sha256"] for r in src["rows"]}) == 4655
    assert {p for r in src["rows"] for p in r["phonemes"]} == {p for r in train for p in r["phonemes"]}
    write(B / "source.json", src)
    sid = sha(B / "source.json")
    ann.update(source=sid, original_alignment=changes["alignment"])
    write(B / "sentence-ctc.json", ann)
    manifest = {k: edits[k]["gaps"] if k in edits else g for k, g in gaps["gaps"].items() if k in selected}
    for r in ann["rows"]:
        grid = guidance(r["phones"], r["ctc_ends_samples"], manifest[r["clip_id"]])
        assert int((grid.sum(0) > 0).sum()) == len(r["ctc_ends_samples"])
    write(B / "gap-review/gaps.json", dict(source=sid, alignment=sha(B / "sentence-ctc.json"), gaps=manifest))
    qc = read(D / "timing-summary.json")
    qc["metrics"] = [v for v in qc["metrics"] if v["clip_id"] in selected]
    assert len(qc["metrics"]) == 4535 and all(not r["flags"] for r in qc["metrics"])
    for m in qc["metrics"]:
        if m["clip_id"] in edits:
            m["seconds"] = edits[m["clip_id"]]["samples"] / 24000
    qc.update(source=sid, gap_sha=sha(B / "gap-review/gaps.json"), score_basis="pre-trim CTC audit")
    write(B / "timing-summary.json", qc)
    write(
        B / "filtered-split.json",
        dict(source=sid, train=pick["train"], validation=pick["validation"], test=pick["test"], reserve=[]),
    )
    write(B / "panel-ids.json", panel)
    write(B / "e4-settings.plan.json", SETTINGS)
    gate = read(D / "gate.json")
    assert gate["automatic_checks_pass"]
    seconds = sum(r["samples"] for r in train) / 24000
    assert 9 * 3600 <= seconds <= 10.5 * 3600 and abs(seconds - pick["training_seconds"]) < 0.001
    gate.update(
        training_count=len(train),
        seconds=seconds,
        training_hours=seconds / 3600,
        held_onsets=len(hold),
        late_training_starts=0,
        needs_recode=len(edits),
        review_rate_including_holds=pick["review_including_late"],
        review_scope="Original quality review excludes 445 separately approved onset holds",
        training_preview_substitutions=pick["replacements"],
        source=sid,
        domain_hours={
            d: sum(r["samples"] for r in train if r["domain"] == d) / 86400000
            for d in sorted({r["domain"] for r in train})
        },
    )
    gate["checks"].update(clean_starts=True, encoded=False)
    gate["automatic_checks_pass"] = False
    write(B / "pending.json", gate)
    print("Batch 1", len(train), seconds, len(edits), len(val), len(hold))


def encode():
    from streaming_tts.codec import MimiCodec
    from .syspin import ROOT

    torch.set_num_threads(3)
    assert torch.cuda.is_available()
    rows = read(B / "source.json")["rows"]
    gate = read(B / "pending.json")
    cert = read(D / "codes-verified.json")
    assert cert["source"] == sha(D / "source.json") and cert["eight"] == sha(D / "staged8.npz")
    orig = {r["clip_id"]: r for r in read(D / "source.json")["rows"]}
    codec = MimiCodec(ROOT / "artifacts/mimi/receipt.json", device="cuda", codebooks=8)
    assert codec.identity == read(D / "staged8.json")["codec"]
    out = {}
    new = 0
    reserved = set(read(B / "filtered-split.json")["test"])
    with np.load(D / "staged8.npz", allow_pickle=False) as cache:
        for r in rows:
            k = r["clip_id"]
            assert k not in out and k not in reserved
            path = Path(r["audio"])
            assert sha(path) == r["audio_sha256"]
            if orig[k]["audio_sha256"] == r["audio_sha256"]:
                a = cache[k]
            else:
                assert r.get("cut_samples") and r["split"] == "train"
                codes, samples = codec.encode(path, whole_clip=True)
                assert samples == r["samples"]
                a = codes.numpy().astype(np.int16)
                new += 1
                if new % 10 == 0 or new == 293:
                    write(B / "encoding.json", dict(new=new, total=293))
                    print("Mimi", new, flush=True)
            assert a.shape == ((r["samples"] + 1919) // 1920, 8) and a.min() >= 0 and a.max() <= 2047
            out[k] = a
    assert new == 293 and len(out) == 4655 and sha(B / "source.json") == gate["source"]
    np.savez_compressed(B / "staged8.npz", **out)
    np.savez_compressed(B / "targets4.npz", **{k: a[:, :4] for k, a in out.items()})
    with (
        np.load(B / "targets4.npz", allow_pickle=False) as a,
        np.load(B / "staged8.npz", allow_pickle=False) as b,
    ):
        assert set(a.files) == set(b.files) == set(out)
        for k, v in out.items():
            assert np.array_equal(a[k], v[:, :4]) and np.array_equal(b[k], v)
    write(
        B / "codes-verified.json",
        dict(
            source=gate["source"],
            codec=codec.identity,
            eight=sha(B / "staged8.npz"),
            four=sha(B / "targets4.npz"),
            frames=sum(len(v) for v in out.values()),
            clips=len(out),
            new=new,
            reused=len(out) - new,
        ),
    )
    gate["checks"]["encoded"] = True
    gate.update(automatic_checks_pass=all(gate["checks"].values()), needs_recode=0)
    assert gate["automatic_checks_pass"]
    write(B / "gate.json", gate)


if __name__ == "__main__":
    import sys

    {"build": build, "encode": encode}[sys.argv[1]]()
