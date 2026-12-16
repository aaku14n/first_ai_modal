"""Evaluation hooks for a prepared, cloud-only E6 continuation."""

from collections import defaultdict
from pathlib import Path
from statistics import fmean


def near_end(complete, heard, quiet_frames, center, last_spoken):
    return complete and heard and quiet_frames >= 6 and center >= last_spoken - 0.5


class WarmCodec:
    """Stream without per-request graph capture. Count every chunk and any silence fallback."""

    def __init__(self, codec, model):
        import torch

        self.codec = codec
        self.model = model
        self.frame = torch.empty((1, 8, 1), device="cuda", dtype=torch.long)

    def decode_frames(self, frames):
        import numpy as np
        from moshi.utils.compile import no_cuda_graph

        self.backup = False
        heard = False
        quiet = 0
        with no_cuda_graph(), self.codec.model.streaming(1):
            for frame in frames:
                self.frame.copy_(frame.reshape(1, 8, 1))
                a = self.codec.model.decode(self.frame)[0, 0].float().cpu().numpy().copy()
                if not np.isfinite(a).all():
                    raise ValueError("Invalid PCM")
                active = bool(np.mean(a * a) >= 1e-5 or np.abs(a).max() >= 0.02)
                heard |= active
                quiet = 0 if active else quiet + 1
                yield a
                if near_end(
                    self.owner.complete,
                    heard,
                    quiet,
                    float(self.model.stream_focus[-1].item()),
                    self.owner.last,
                ):
                    self.backup = True
                    break


class Voice:
    def __init__(self, model, style):
        self.model = model
        self.style = style

    def stream(self, source, **kw):
        self.complete = False
        self.last = 0

        def trace():
            pos = -1
            for tokens, end in source:
                self.complete = end
                for token in tokens:
                    if token > 1:
                        pos += 1
                    if 1 < token <= 80:
                        self.last = pos
                yield tokens, end

        yield from self.model.stream(trace(), style_id=self.style, **kw)


class Assessment:
    def __init__(self, codec, recognizer, speaker_embedding, reference_centroids, folder):
        self.codec = codec
        self.asr = recognizer
        self.embed = speaker_embedding
        self.refs = reference_centroids
        self.folder = Path(folder)

    def __call__(self, m, legacy, examples, ids, keys, epoch):
        import numpy as np
        import soundfile as sf
        import torch

        from e6_prep.conditioning import prepare_row, vector
        from flat_rasa.e2_score import errors
        from flat_rasa.e4_plan import SETTINGS
        from flat_rasa.e4_whisper import speech_samples
        from flat_rasa.e5_before_main import PAIRS, SEEDS
        from flat_rasa.e5_eval_metrics import pauses, pitch_slope
        from flat_rasa.e5_punct import encode
        from flat_rasa.e5_stream_eval import measure
        from flat_rasa.model import SEED
        from streaming_tts.monitoring import normalized

        def cosine(a, b):
            a, b = np.asarray(a), np.asarray(b)
            norm = float(np.linalg.norm(a) * np.linalg.norm(b))
            if not norm > 0:
                raise ValueError("Empty reference")
            return float(np.clip(a @ b / norm, -1, 1))

        dst = self.folder / f"round-{epoch:02d}"
        dst.mkdir(parents=True, exist_ok=False)
        codec = WarmCodec(self.codec, m)

        def play(tokens, seed, slot=0, style=0, q=0, gap=0.06):
            voice = Voice(m, style)
            codec.owner = voice
            times = []
            codes, a, stats = measure(voice, codec, tokens, gap, seed, slot, q, timings=times)
            trace = torch.cat([x.flatten() for x in m.stream_focus]).tolist()
            stats.update(
                frame_ms=times, silence_backup=codec.backup, center=trace[-1], last_spoken=voice.last
            )
            return a, trace, stats

        play(legacy.rows[keys[0]]["runtime_ids"], SEED, gap=0)
        torch.cuda.synchronize()

        def item(row, x, frames, seed, slot, style, q, index):
            pcm, trace, stats = play(x, seed, slot, style, q)
            path = dst / f"{index:04d}.wav"
            sf.write(path, pcm * min(1, 0.999 / max(1e-8, float(abs(pcm).max()))), 24000, subtype="PCM_16")
            samples = speech_samples(path)
            segs, _ = self.asr.transcribe(
                samples,
                task="transcribe",
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                vad_filter=False,
                **SETTINGS["evaluation"]["whisper"],
            )
            heard = " ".join(z.text.strip() for z in segs).strip()
            expected = row.get("text_original") or row.get("text_norm") or row["text"]
            e = errors(expected, heard)
            out = dict(
                clip_id=row["clip_id"],
                file=path.name,
                cer=min(100, 100 * e["character_edits"] / e["characters"]),
                wer=100 * e["word_edits"] / e["words"],
                cap=bool(stats["frame_cap"] and not stats["silence_backup"]),
                offset=(stats["frames"] - frames) * 0.08,
                stalls=stats["stalls"],
                timing=stats,
                last_word_matches=normalized(expected).split()[-1:] == normalized(heard).split()[-1:],
                pauses=pauses(row, pcm, trace, True),
            )
            return out, samples

        syspin = []
        for i, k in enumerate(keys):
            r = legacy.rows[k]
            syspin.append(item(r, r["runtime_ids"], len(legacy.items[k][1]), SEED + i, 0, 0, 0, i)[0])
        by_voice = defaultdict(list)
        for k, (row, arr) in sorted(examples.items()):
            if row["split"] == "validation":
                by_voice[row["speaker_id"]].append((row, arr))
        detail = {}
        i = len(keys)
        for speaker in sorted(by_voice):
            scores = []
            for row, arr in by_voice[speaker][:5]:
                r = prepare_row(row, legacy.vocab)
                slot, style, q = vector(row, ids)
                out, wave = item(r, r["phone_ids"], len(arr), SEED + i, slot, style, q, i)
                emb = self.embed(wave)
                out.update(
                    similarity=cosine(emb, self.refs[speaker]),
                    syspin_similarity=cosine(emb, self.refs["spk_0001"]),
                )
                scores.append(out)
                i += 1
            detail[speaker] = dict(
                rows=scores,
                sounds_like_syspin=None,
                **{f: fmean(r[f] for r in scores) for f in ["cer", "wer", "similarity", "syspin_similarity"]},
            )
        questions = []
        if len(PAIRS) != 30:
            raise ValueError("Expected 30 question pairs")
        for seed in SEEDS:
            for j, t in enumerate(PAIRS):
                slopes = [
                    pitch_slope(play(encode(t + mark, legacy.vocab), seed + j, q=q, gap=0)[0])
                    for q, mark in enumerate(["।", "?"])
                ]
                questions.append(dict(seed=seed, pair=j, statement=slopes[0], question=slopes[1]))
        return dict(syspin=syspin, speakers=detail, questions=questions)
