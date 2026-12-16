"""Frozen Mimi with explicit revision/checksum and stateful frame decoding."""

import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .data import digest


class MimiCodec:
    sample_rate = 24000
    frame_samples = 1920

    def __init__(self, receipt: Path, device="cpu", codebooks=8):
        from moshi.models import loaders

        info = json.loads(receipt.read_text())
        weights = receipt.parent / info["filename"]
        if digest(weights) != info["sha256"]:
            raise ValueError("Mimi weights do not match the staged checksum")
        self.model = loaders.get_mimi(weights, device=device, num_codebooks=codebooks)
        self.model.eval().requires_grad_(False)
        self.device = device
        self.codebooks = codebooks
        self.identity = {
            "repo": info["repo"],
            "revision": info["revision"],
            "sha256": info["sha256"],
            "codebooks": codebooks,
            "sample_rate": self.sample_rate,
            "frame_samples": self.frame_samples,
            "moshi_version": "0.2.13",
        }

    @torch.no_grad()
    def encode(self, path: Path, *, whole_clip=False) -> tuple[torch.Tensor, int]:
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != self.sample_rate or audio.shape[1] != 1:
            raise ValueError("Expected 24 kHz mono audio; explicit preprocessing required")
        if not len(audio) or not np.isfinite(audio).all():
            raise ValueError("Empty or non-finite audio")
        original = len(audio)
        padding = (-original) % self.frame_samples
        audio = np.pad(audio[:, 0], (0, padding))
        frames = []
        if whole_clip:
            # Offline causal attention avoids overflowing the streaming KV ring buffer
            # when encoding a long utterance in one call. Runtime decoding stays incremental.
            chunk = torch.from_numpy(audio).to(self.device)[None, None]
            codes = self.model.encode(chunk).cpu()
            return codes[0].transpose(0, 1).contiguous(), original
        # Cache each clip independently under the same causal conditions as runtime.
        with self.model.streaming(1):
            for start in range(0, len(audio), self.frame_samples):
                chunk = torch.from_numpy(audio[start : start + self.frame_samples]).to(self.device)[
                    None, None
                ]
                frames.append(self.model.encode(chunk).cpu())
        return torch.cat(frames, dim=-1)[0].transpose(0, 1).contiguous(), original

    @torch.inference_mode()
    def decode_frames(self, frames):
        """Consume a lazy frame iterator and yield PCM before requesting its next frame."""
        with self.model.streaming(1):
            for frame in frames:
                codes = frame.to(device=self.device, dtype=torch.long).reshape(1, self.codebooks, 1)
                audio = self.model.decode(codes)[0, 0].float().cpu().numpy()
                if not np.isfinite(audio).all():
                    raise ValueError("Decoder produced non-finite audio")
                yield audio


def stage_codec(directory: Path):
    from huggingface_hub import HfApi, hf_hub_download

    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "receipt.json"
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if digest(directory / info["filename"]) != info["sha256"]:
            raise ValueError("Existing staged Mimi checksum mismatch")
        return info
    repo = "kyutai/moshiko-pytorch-bf16"
    filename = "tokenizer-e351c8d8-checkpoint125.safetensors"
    revision = HfApi().model_info(repo).sha
    path = Path(hf_hub_download(repo, filename, revision=revision, local_dir=directory))
    info = {
        "repo": repo,
        "revision": revision,
        "filename": filename,
        "sha256": digest(path),
        "license": "CC-BY-4.0",
        "component": "Mimi codec only; no Moshi generator weights",
    }
    receipt.write_text(json.dumps(info, indent=2))
    return info
