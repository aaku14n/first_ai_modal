"""Frame conditioning for a single sentence, including cross-word and non-speech spans."""
import math
import torch
from torch import nn
from .phone_clock import PhoneClock, duration_weights

FRAME = 1920
TICK = 240


def intervals(sizes, frames):
    """Sample-accurate occupancy, followed by one end-marker query."""
    if any(type(n) is not int or n < 0 for n in sizes) or not 0 < sum(sizes) <= frames * FRAME:
        raise ValueError("Invalid sentence timeline")
    if frames != math.ceil(sum(sizes) / FRAME):
        raise ValueError("Unaccounted frames")
    matrix = torch.zeros(frames + 1, len(sizes) + 1)
    pos = 0
    for j, n in enumerate(sizes + [frames * FRAME - sum(sizes)]):
        end = pos + n
        while pos < end:
            f = pos // FRAME
            stop = min(end, (f + 1) * FRAME)
            matrix[f, j] = (stop - pos) / FRAME
            pos = stop
    matrix[-1, -1] = 1.
    return matrix


def gaussian_weights(sizes, idx, hard):
    """Integrate each phone's Gaussian over 80 ms bins. Never diffuse across gaps.

    Mean = midpoint. Sigma = half the phone width, at least a quarter frame.
    Area scales with duration so short sounds do not dominate long ones.
    Preserve the speech occupancy of each contiguous run in each frame.
    """
    n = hard.shape[1] - 2
    if len(idx) != len(sizes)+1 or idx[-1] != n+1:
        raise ValueError("Unexpected timing layout")
    result = hard.clone()
    edges = torch.arange(hard.shape[0], dtype=torch.float64)[:, None] * FRAME
    runs = []
    pos = 0
    for col, length in zip(idx[:-1], sizes, strict=True):
        if col == n:
            if length and runs and runs[-1]:
                runs.append([])
        else:
            if not runs:
                runs.append([])
            runs[-1].append((col,pos,length))
        pos += length
    for run in runs:
        if not run:
            continue
        cols,starts,durations = zip(*run)
        width = torch.tensor(durations, dtype=edges.dtype)
        means = torch.tensor(starts, dtype=edges.dtype) + width/2
        sigma = (width/2).clamp_min(FRAME/4)
        z = ((edges-means)/sigma).clamp(-3.,3.)
        area = torch.diff(torch.erf(z/math.sqrt(2.)),dim=0)*width
        mass = hard[:-1,list(cols)].sum(dim=1,keepdim=True)
        share = area / area.sum(dim=1,keepdim=True).clamp_min(1e-20)
        result[:-1,list(cols)] = (share*mass).to(hard.dtype)
    return result


class SharedClock(PhoneClock):
    """Gap and codec padding each get their own attention key."""
    def __init__(self, width, heads, minimum, gaussian=False, *, dual=False):
        super().__init__(width, heads, minimum)
        self.dual = dual
        self.gaussian = gaussian
        self.special = nn.Parameter(torch.randn(2, width) * .02)
        self.gap_duration = nn.Sequential(nn.Linear(2 * width, 64), nn.GELU(), nn.Linear(64, 1))

    def prepare_batch(self, encoded, frame_counts, timings, peaks=None):
        """Build independent timelines. Pad queries with each clip's own EOS mask."""
        pooled, estimate, words, keys, owners = encoded
        if isinstance(timings, dict):
            timings = [timings]
        if peaks is None:
            peaks = [None] * len(words)
        if not len(words) == len(frame_counts) == len(timings) == len(peaks):
            raise ValueError("One shared timing target per recording required")
        max_frames = max(frame_counts)
        memories, hints, masks, costs = [], [], [], []
        phone_counts = (owners >= 0).sum(1).tolist()
        # The longest word list and longest phone list can belong to different clips.
        max_keys = max(n + 2 + (len(w) if self.dual else 0)
                       for n, w in zip(phone_counts, words, strict=True))
        for i, (n, count, timing, confidence) in enumerate(zip(
                phone_counts, frame_counts, timings, peaks, strict=True)):
            if timing is None:
                raise ValueError("Shared training requires a timing target")
            w = len(words[i])
            one = (pooled[i:i+1,:w], estimate[i:i+1,:w], [words[i]],
                   keys[i:i+1,:n], owners[i:i+1,:n])
            args = None if confidence is None else [confidence]
            memory, hint, mask, cost, _ = self.prepare(one, count, timing, args)
            memories.append(memory[0])
            hints.append(hint[0])
            costs.append(cost)
            # Every query needs at least one valid key, even when ignored in the loss.
            extra = mask[:, -1:].expand(-1, max_frames-count, -1)
            mask = torch.cat((mask, extra), dim=1)
            masks.append(torch.nn.functional.pad(mask, (0, max_keys-memory.shape[1]),
                         value=float("-inf") if self.gaussian else True))
        pad = nn.utils.rnn.pad_sequence
        return (pad(memories, batch_first=True), pad(hints, batch_first=True),
                torch.cat(masks, dim=0), torch.stack(costs).mean())

    def prepare(self, encoded, limit, target=None, peaks=None, metadata=None):
        pooled, estimate, words, keys, owners = encoded
        if len(words) != 1:
            raise ValueError("Shared timing pilot expects one sentence")
        owner = owners[0].tolist()
        lengths = [owner.count(i) for i in range(len(words[0]))]
        phone = self.predict(pooled, keys, owners)[0]
        blank = torch.zeros_like(pooled[:, :1])
        gap_ctx = torch.cat((torch.cat((blank, pooled), 1), torch.cat((pooled, blank), 1)), -1)
        gap = self.gap_duration(gap_ctx)[0, :, 0]
        if target is not None:
            ds, gaps = target['samples'], target['gaps']
            if list(map(len, ds)) != lengths or len(gaps) != len(ds)+1:
                raise ValueError("Timing labels do not match the input phones")
            if any(n < self.minimum*TICK for row in ds for n in row):
                raise ValueError("Phone below minimum")
            truth = phone.new_tensor([n for row in ds for n in row]) / TICK
            weights = duration_weights([ds], peaks, truth[None])[0]
            cost = ((phone - truth.log()).square() * weights).sum() / weights.sum()
            cost = cost + (estimate[0] - estimate.new_tensor([sum(row)/FRAME for row in ds]).log()).square().mean()
            cost = cost + (gap - (gap.new_tensor(gaps)/TICK).log1p()).square().mean()
        else:
            # Text alone determines phone, gap, and word lengths. Round once per
            # word to 10 ms, and only round the complete sentence to codec frames.
            cost = None
            gaps = [round(max(0, math.expm1(min(6., v)))) * TICK for v in gap.tolist()]
            ds = []
            for v, raw in zip(estimate[0].tolist(), phone.split(lengths), strict=True):
                ticks = max(len(raw)*self.minimum, round(math.exp(min(7., v))*8))
                scores = [max(0., math.exp(min(7., x))-self.minimum) for x in raw.tolist()]
                if not sum(scores):
                    scores = [1.] * len(scores)
                extra = ticks - self.minimum*len(scores)
                exact = [extra*x/sum(scores) for x in scores]
                row = [self.minimum + int(x) for x in exact]
                for i in sorted(range(len(row)), key=lambda i:row[i]-exact[i])[:ticks-sum(row)]:
                    row[i] += 1
                ds.append([n*TICK for n in row])
        sizes, idx, starts = [], [], []
        offset = 0
        for i, row in enumerate(ds):
            sizes.append(gaps[i])
            idx.append(len(owner))
            starts.append(sum(sizes))
            sizes.extend(row)
            idx.extend(range(offset, offset+len(row)))
            offset += len(row)
        sizes.append(gaps[-1])
        idx.extend((len(owner),len(owner)+1))
        frames = math.ceil(sum(sizes)/FRAME)
        if frames > limit or (target is not None and frames != limit):
            raise ValueError("Frame count mismatch")
        mat = intervals(sizes, frames)
        weights = mat.new_zeros((frames+1, len(owner)+2))
        weights.index_add_(1, torch.tensor(idx), mat)
        occupancy = weights
        if self.gaussian:
            weights = gaussian_weights(sizes, idx, occupancy)
        weights = weights.to(keys.device)
        memory = torch.cat((keys, self.special[None]), 1)
        # Float masks are additive attention biases. Zero probability stays blocked.
        bias = weights.log() if self.gaussian else (weights == 0)
        mask = bias[None].expand(self.heads, -1, -1).contiguous()
        by_word = torch.nn.functional.one_hot(owners[0],len(ds)).to(keys.dtype)
        mix = weights[:, :len(owner)] @ by_word
        positions = torch.arange(frames+1, device=keys.device)[:,None]
        phase = (positions - owners.new_tensor([s//FRAME for s in starts])).clamp(0,32)
        hint = weights @ memory[0] + mix @ self.current(pooled[0]) + (mix[:,:,None]*self.phase(phase)).sum(1)
        if metadata is not None:
            metadata.update(planned_frames=frames, clock_words=words[0], phone_samples=ds,
                            gap_samples=gaps, sample_rate=24000, word_start_samples=starts,
                            shared_frames=int((((occupancy[:,:len(owner)] @ by_word.cpu())>0).sum(1)>1).sum().item()))
        if self.dual:
            # Heads 0/1 use phone keys, heads 2/3 pooled words. Share gap and
            # padding keys without giving either group access to the other keys.
            memory = torch.cat((memory, pooled), 1)
            p = torch.cat((weights, torch.zeros_like(mix)), dim=1)
            w = torch.cat((torch.zeros_like(weights[:, :-2]), weights[:, -2:], mix), dim=1)
            mask = torch.stack((p,p,w,w)).log()
        return memory, hint[None], mask, cost, frames


def dual_diagonal(attention, targets, words, owners, bandwidth):
    """Score relative token position separately for each head group, excluding gaps and EOS."""
    losses = []
    for i, target in enumerate(targets):
        n = int((owners[i] >= 0).sum())
        for heads, first, length in ((slice(0,2),0,n), (slice(2,4),n+2,len(words[i]))):
            a = torch.stack([x[i,heads,:len(target),first:first+length] for x in attention])
            t = torch.arange(len(target),device=a.device,dtype=a.dtype)/len(target)
            k = torch.arange(length,device=a.device,dtype=a.dtype)/length
            cost = 1 - torch.exp(-.5*((t[:,None]-k)/bandwidth).square())
            losses.append((a*cost).sum()/a.sum().clamp_min(1e-6))
    return torch.stack(losses).mean()
