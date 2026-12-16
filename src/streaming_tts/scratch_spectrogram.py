"""Small random-initialized character-to-linear-spectrogram diagnostic.

Tacotron-inspired, not a reproduction. Waveform synthesis uses Griffin–Lim;
no learned codec, vocoder, text encoder weights or alignment model is loaded.
"""
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    vocab_size: int
    width: int = 192
    bins: int = 513
    reduction: int = 4
    sample_rate: int = 16000
    n_fft: int = 1024
    hop: int = 256
    representation: str = 'legacy_db'


def encode_magnitude(magnitude, representation, n_fft=1024):
    if representation == 'power':
        # At unit PCM peak, the sum of the Hann window bounds magnitude.
        return (magnitude / (n_fft / 2)).pow(.25)
    if representation != 'legacy_db':
        raise ValueError('Unknown spectrum representation')
    return ((20 * torch.log10(magnitude.clamp_min(1e-5)) + 100) / 120).clamp(0, 1)


def decode_magnitude(features, representation, n_fft=1024):
    if representation == 'power':
        return (n_fft / 2) * features.pow(4)
    if representation != 'legacy_db':
        raise ValueError('Unknown spectrum representation')
    return 10 ** ((features.clamp(0, 1) * 120 - 100) / 20)


class ScratchTTS(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d = cfg.width
        self.embedding = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.convs = nn.Sequential(nn.Conv1d(d, d, 5, padding=2), nn.ReLU(),
                                   nn.Conv1d(d, d, 5, padding=2), nn.ReLU())
        self.encoder = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.prenet = nn.Sequential(nn.Linear(cfg.bins, 128), nn.ReLU(), nn.Dropout(.5),
                                    nn.Linear(128, 128), nn.ReLU(), nn.Dropout(.5))
        self.query = nn.GRUCell(128 + d, d)
        self.keys = nn.Linear(d, 128, bias=False)
        self.query_projection = nn.Linear(d, 128, bias=False)
        self.location = nn.Conv1d(2, 32, 31, padding=15, bias=False)
        self.location_projection = nn.Linear(32, 128, bias=False)
        self.energy = nn.Linear(128, 1, bias=False)
        self.decoder = nn.GRUCell(2 * d, d)
        self.acoustic = nn.Linear(2 * d, cfg.bins * cfg.reduction)
        self.stop = nn.Linear(2 * d, 1)

    def encode(self, ids, lengths):
        mask = torch.arange(ids.shape[1], device=ids.device)[None] < lengths[:, None]
        x = self.embedding(ids) * mask[..., None]
        # Mask between convolutions so padded positions cannot carry features back inward.
        x = F.relu(self.convs[0](x.transpose(1, 2))) * mask[:, None]
        x = F.relu(self.convs[2](x)) * mask[:, None]
        packed = nn.utils.rnn.pack_padded_sequence(x.transpose(1, 2), lengths.cpu(),
                                                   batch_first=True, enforce_sorted=False)
        y, _ = self.encoder(packed)
        memory, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=ids.shape[1])
        return memory, mask, self.keys(memory)

    def initial(self, memory):
        b, n, d = memory.shape
        z = memory.new_zeros
        return z(b, d), z(b, d), z(b, d), z(b, n), z(b, n)

    def step(self, previous, state, memory, mask, keys):
        h, decoder_h, context, attention, cumulative = state
        h = self.query(torch.cat((self.prenet(previous), context), -1), h)
        location = self.location_projection(self.location(torch.stack((attention, cumulative), 1)).transpose(1, 2))
        energy = self.energy(torch.tanh(keys + self.query_projection(h)[:, None] + location)).squeeze(-1)
        attention = energy.masked_fill(~mask, -torch.inf).softmax(-1)
        context = torch.bmm(attention[:, None], memory).squeeze(1)
        decoder_h = self.decoder(torch.cat((h, context), -1), decoder_h)
        joined = torch.cat((decoder_h, context), -1)
        frames = self.acoustic(joined).sigmoid().reshape(-1, self.cfg.reduction, self.cfg.bins)
        return frames, self.stop(joined).squeeze(-1), attention, (h, decoder_h, context, attention, cumulative + attention)

    def forward(self, ids, text_lengths, target):
        memory, mask, keys = self.encode(ids, text_lengths)
        state = self.initial(memory)
        previous = target.new_zeros(len(ids), self.cfg.bins)
        outputs, stops, attentions = [], [], []
        for start in range(0, target.shape[1], self.cfg.reduction):
            frames, stop, attention, state = self.step(previous, state, memory, mask, keys)
            outputs.append(frames); stops.append(stop); attentions.append(attention)
            previous = target[:, min(start + self.cfg.reduction, target.shape[1]) - 1]
        return torch.cat(outputs, 1)[:, :target.shape[1]], torch.stack(stops, 1), torch.stack(attentions, 1)

    @torch.no_grad()
    def generate(self, ids, max_groups=180):
        if len(ids) != 1:
            raise ValueError('Generation intentionally handles one prompt at a time')
        prior = self.training
        self.eval()
        try:
            lengths = torch.tensor([ids.shape[1]], device=ids.device)
            memory, mask, keys = self.encode(ids, lengths)
            state = self.initial(memory)
            previous = memory.new_zeros(1, self.cfg.bins)
            frames, attentions = [], []
            stopped = False
            for group in range(max_groups):
                frame, stop, attention, state = self.step(previous, state, memory, mask, keys)
                frames.append(frame[0]); attentions.append(attention[0])
                previous = frame[:, -1]
                if group >= 8 and stop.sigmoid().item() > .5:
                    stopped = True
                    break
            return torch.cat(frames), torch.stack(attentions), stopped
        finally:
            self.train(prior)


def objective(model, ids, text_lengths, target, frame_lengths):
    predicted, stop, attention = model(ids, text_lengths, target)
    valid = torch.arange(target.shape[1], device=target.device)[None] < frame_lengths[:, None]
    error = predicted - target
    acoustic = ((error.abs() + error.square()) * valid[..., None]).sum() / (valid.sum() * target.shape[-1])
    if model.cfg.representation == 'power':
        # Each frame also pays for lost structure in square-root magnitude.
        # This avoids assigning nearly all the loss to the many low-energy bins.
        diff = (predicted.square() - target.square()).square().sum(-1)
        relative = (diff / (target.pow(4).sum(-1) + .1) + 1e-8).sqrt()
        acoustic = acoustic + .1 * relative[valid].mean()
    groups = (frame_lengths + model.cfg.reduction - 1) // model.cfg.reduction
    t = torch.arange(stop.shape[1], device=target.device)[None]
    stop_targets = (t >= groups[:, None] - 1).float()
    stop_valid = t < groups[:, None]
    stopping = (F.binary_cross_entropy_with_logits(stop, stop_targets, reduction='none', pos_weight=target.new_tensor(5.)) * stop_valid).sum() / stop_valid.sum()
    # Soft diagonal prior only; no pretrained forced alignment or reference duration at inference.
    text_position = torch.arange(ids.shape[1], device=target.device)[None, None] / text_lengths[:, None, None]
    time_position = t[..., None] / groups[:, None, None]
    penalty = 1 - torch.exp(-(text_position - time_position).square() / (2 * .2 ** 2))
    guidance = (attention * penalty * stop_valid[..., None]).sum() / stop_valid.sum()
    return acoustic + .1 * stopping + .1 * guidance, {'acoustic': acoustic, 'stop': stopping, 'guidance': guidance}


def make_batch(rows, spectra, vocabulary, device='cpu'):
    texts = [torch.tensor([vocabulary[c] for c in r['text']], dtype=torch.long) for r in rows]
    targets = [spectra[r['clip_id']] for r in rows]
    return (nn.utils.rnn.pad_sequence(texts, batch_first=True).to(device),
            torch.tensor([len(t) for t in texts], device=device),
            nn.utils.rnn.pad_sequence(targets, batch_first=True).to(device),
            torch.tensor([len(t) for t in targets], device=device))


def playback_level(wave, target_dbfs=-21., max_boost_db=18., ceiling_dbfs=-1.):
    """Offline monitoring gain from the generated waveform alone. Preserve silent clips."""
    if not wave.numel() or not torch.isfinite(wave).all():
        raise ValueError('Expected a finite waveform')
    rms = wave.square().mean().sqrt()
    if rms < 1e-5:
        return wave
    gain = min(10 ** (max_boost_db / 20), 10 ** (target_dbfs / 20) / float(rms),
               10 ** (ceiling_dbfs / 20) / float(wave.abs().max()))
    return wave * gain


def reconstruct(spectrogram, iterations=32, representation='legacy_db', *, hop_length=None):
    import torchaudio
    n_fft = 2 * (spectrogram.shape[-1] - 1)
    if n_fft not in (1024, 1536, 3072):
        raise ValueError("Expected 513, 769 or 1537 frequency bins")
    magnitude = decode_magnitude(spectrogram.T.cpu(), representation, n_fft).contiguous()
    # Non-learned reconstruction. Seed fixes phase initialization for comparisons.
    # Keep CPU reconstruction isolated from the training thread's CUDA dropout RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31415)
        wave = torchaudio.transforms.GriffinLim(n_fft=n_fft, n_iter=iterations, hop_length=hop_length or n_fft//4,
                                               win_length=n_fft, power=1., momentum=.99)(magnitude)
    return wave
