"""Small deterministic E4 checks. No optimization and no held-out audio."""

import numpy as np
import torch

from .e4_batch1 import B as RUN
from .e4_model import K, StreamingModel, coordinates, stop_allowed
from .e4_prepare import read, write
from .e4_quality import timing_flags
from .model import SEED


def setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    return StreamingModel(80).eval()


@torch.inference_mode()
def test_visibility():
    m = setup()
    x = torch.arange(2, 32)[None]
    y = x.clone()
    y[:, 9:] = 48
    f = m.encode(x)[0]
    g = m.encode(y)[0]
    torch.testing.assert_close(f[:, 0], g[:, 0])
    assert (f[:, 1] - g[:, 1]).abs().max() > 1e-5
    m.focus.step.bias.zero_()
    codes = torch.randint(0, 2048, (1, 6, 4))
    ref, stop, att = m(x, codes, inspect=True)
    new, _, _ = m(y, codes, inspect=True)
    assert not att[:, :, :, 9:].any() and att[:, :, :, 8].min() > 0
    torch.testing.assert_close(ref, new)
    changed = codes.clone()
    changed[:, 2:] = (changed[:, 2:] + 1) % 2048
    b = m(x, changed)[0]
    torch.testing.assert_close(ref[:, :2], b[:, :2])
    torch.testing.assert_close(ref[:, 2, 0], b[:, 2, 0])
    assert not torch.equal(m(x, codes, speaker_id=1)[0], ref)


@torch.inference_mode()
def test_spaces_padding():
    m = setup()
    x = torch.tensor([[2, 3, 1, 4, 5, 1, 6, 7, 8, 9, 10, 11, 1, 12, 1, 0], [3, 1, 4, 1] + [0] * 12])
    codes = torch.randint(0, 2048, (2, 5, 4))
    out, _, att = m(x, codes, inspect=True)
    assert torch.isfinite(out).all()
    assert not att.masked_select(x[:, None, None].eq(0)).any()
    assert not att.masked_select(coordinates(x)[:, None, None] > m.center.ceil()[:, None, :, None] + K).any()
    torch.testing.assert_close(att.sum(-1), torch.ones_like(att.sum(-1)))


def test_stop_and_quality():
    assert not bool(stop_allowed(torch.tensor(2.0), False))
    assert bool(stop_allowed(torch.tensor(2.0), True))
    assert not bool(stop_allowed(torch.tensor(-2.0), True))
    assert not timing_flags(np.array([480, 1000, 481]), 0.23, 0.5)
    assert not timing_flags(np.array([479, 2000, 4000]), 0.1, 0.4)
    assert not timing_flags(np.array([240, 9600, 1200, 1200]), 0.3, 0.3)
    assert timing_flags(np.array([240, 500, 500]), 0.1, 0.4) == ["short_fraction"]
    for sizes in ([240] * 4 + [1200] * 12, [1200] * 12 + [240] * 4):
        assert timing_flags(np.array(sizes), 0.1, 0.4) == ["edge_run"]
    assert not timing_flags(np.array([240] * 3 + [1200] * 12), 0.1, 0.4)
    assert timing_flags(np.array([9601]), 0.1, 0.4) == ["long_phone"]
    assert timing_flags(np.array([1000, 1000, 1000]), 0.7, 0.4)


@torch.inference_mode()
def test_cache():
    m = setup()
    m.stop[-1].weight.zero_()
    m.stop[-1].bias.fill_(-10)
    d = read(RUN / "source.json")
    rows = [r for r in d["rows"] if r["split"] == "train"][:3]
    result = []
    for r in rows:
        x = torch.tensor([r["phone_ids"]])
        limit = (r["samples"] + 1919) // 1920
        full, att, _ = m.generate(x, seed=SEED, limit=limit, cached=False)
        cached, maps, _ = m.generate(x, seed=SEED, limit=limit, cached=True)
        assert torch.equal(full, cached)
        torch.testing.assert_close(att, maps, atol=1e-5, rtol=1e-4)
        from .syspin_features import groups

        words = groups(r["phonemes"])
        chunks = [([d["vocab"][p] for p in word] + [1], i + 1 == len(words)) for i, word in enumerate(words)]
        import itertools

        stream = torch.stack([row[0] for row in itertools.islice(m.stream(chunks), limit)])
        assert torch.equal(stream, cached[0])
        result.append(dict(clip=r["clip_id"], frames=limit, cached_equal=True, streamed_equal=True))
    write(RUN / "cache-check.json", result)


def test_training_contract():
    from . import train_e4 as tr

    m = setup()
    names = [str(i) for i in range(16)]
    items = {
        k: (torch.tensor([i + 2, 1, 5, 6, 1]), torch.randint(0, 2048, (7 + i % 3, 4)))
        for i, k in enumerate(names)
    }
    guides = {k: torch.zeros(len(y), len(x)) for k, (x, y) in items.items()}
    for g in guides.values():
        g[:, 0] = 1
    m.train()
    loss, _ = tr.step_loss(m, items, names, guides, "cpu")
    loss.backward()
    assert torch.isfinite(loss) and m.speakers.weight.grad[0].norm() > 0
    assert not m.speakers.weight.grad[1:].any()
    assert m.focus.step.weight.grad.norm() > 0
    assert all(h.weight.grad.norm() > 0 for h in m.depth.heads)
    assert abs(tr.rate(500, 12000) - 3e-4) < 1e-10 and abs(tr.rate(12000, 12000) - 3e-5) < 1e-10
    assert tr.adjust_clip(10, np.full(16, 14.0), 501) == 20 and tr.adjust_clip(10, np.full(16, 14.0), 1) == 10
    assert tr.WEIGHTS == [1, 0.5, 1, 1]
    stats = tr.evaluate(m, items, names)
    assert all(0 <= stats[f"accuracy_book{i}_pct"] <= 100 for i in range(1, 5))
    assert all(np.isfinite(v) for v in stats.values())


def test_alignment_grid():
    from .e4_quality import boundaries

    a = dict(
        phones=[["a", "b"], ["c"]],
        ctc_ends_samples=[720, 1440, 2160],
        ctc_peaks=[0.4, 0.8, 0.9],
        audio_sha256="x",
        samples=2160,
    )
    b = dict(phonemes=["a", "b", " ", "c", " "], samples=2160, audio_sha256="x")
    sizes, _ = boundaries(a, b)
    assert list(sizes) == [720] * 3


def test_pause_target():
    from .e4_gaps import guidance, protect, measurements
    from .position import position_loss

    guide = guidance([["k", "ə", "ɽ"], ["t"]], [960, 1680, 1920, 7680], [(1920, 5760)])
    assert guide.shape == (4, 6)
    assert guide[0].tolist() == [0.5, 0.375, 0.125, 0, 0, 0]
    assert not guide[1:3].any() and guide[3, 4] == 1
    center = torch.ones((1, 4), requires_grad=True)
    position_loss(center, torch.arange(6)[None], guide[None]).backward()
    assert not center.grad[0, 1:3].any() and center.grad[0, 3] != 0
    assert protect([4800, 5040, 6000, 12000], [(1200, 9600)]) == [(1200, 4800), (6000, 9600)]
    y = np.r_[np.full(1920, 0.005), np.zeros(11520), np.full(2400, 0.1)]
    assert measurements(y) == ([(1920, 13440)], 0, 13440)


def test_starts():
    from .e4_starts import choose, shifted

    samples = np.zeros(24000)
    samples[13440:] = 0.1
    assert choose(samples, 13440, 12960, 13680) == "early_or_equal_phone"
    assert choose(samples, 13440, 13440, 13680) == "early_or_equal_phone"
    assert choose(samples, 13440, 13920, 14880) == "candidate"
    assert choose(samples, 13440, 13920, 14880, True) == "earlier_acoustic_label"
    assert choose(samples, 13440, 16080, 17040) == "burst_too_long"
    ends, gaps = shifted([14880, 15120, 24000], [[1920, 13440], [16800, 21600]], 13920)
    assert ends == [2160, 2400, 11280] and gaps == [[0, 1200], [4080, 8880]]


def test_round_reporting(tmp_path):
    from streaming_tts.monitoring import Monitor
    from .e4_batch1 import B

    r = (
        read(B / "trial-passed.json")["metrics"]
        if (B / "trial-passed.json").exists()
        else {
            f"{p}{i}{s}": 1.0
            for i in range(1, 5)
            for p, s in [("accuracy_book", "_pct"), ("validation_book", "")]
        }
    )
    metrics = {
        k: v
        for k, v in r.items()
        if k.startswith(("accuracy_book", "validation_book"))
        or k in ("selection_loss", "swap_gap", "focus_mae")
    }
    metrics.update(
        early_stop_streak=0,
        lr=0.0001,
        round=1,
        train_loss=6.0,
        val_a_loss=6.0,
        grad_pre=1.0,
        grad_post=1.0,
        clip_pct=1.0,
        optimization_loss=6.0,
    )
    monitor = Monitor(tmp_path)
    identity = dict(experiment="e4", branch="e4", dataset_hash="test", architecture_hash="test")
    for n in range(1, 7):
        metrics.update(round=n, validation_book1_mean5=6.1 if n >= 5 else None)
        monitor.ingest(
            dict(
                identity=identity,
                label="E4 test",
                step=n * 284,
                state="running",
                metrics=metrics,
                status=dict(phase="complete", detail="test"),
            )
        )


def test_reporting_failure_does_not_stop_e4(tmp_path):
    from streaming_tts.monitoring import Monitor
    from unittest.mock import patch

    m = Monitor(tmp_path)
    for failure in (ValueError("unknown metric"), OSError("display offline")):
        with patch.object(m, "_ingest", side_effect=failure):
            assert m.ingest(dict(identity=dict(experiment="syspin-e4"), step=284)) is None
