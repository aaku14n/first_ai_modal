"""Optional reproducible LR schedule and independent checkpoint criteria."""
import json, math
from pathlib import Path

def learning_rate(base, step, options=None):
    options = options or {}
    if options.get('kind', 'constant') == 'constant': return base
    if options['kind'] != 'linear': raise ValueError('Unknown LR schedule')
    warmup, total = int(options['warmup_steps']), int(options['total_steps'])
    floor = float(options.get('min_lr_ratio', 0.1))
    if not 0 < warmup < total or not 0 <= floor <= 1 or step < 1:
        raise ValueError('Invalid LR schedule')
    if step <= warmup: return base * step / warmup
    return base * max(floor, 1 - (1 - floor) * (step - warmup) / (total - warmup))

class CheckpointTracker:
    def __init__(self, path, *, patience=0, min_delta=0.0):
        self.path = Path(path)
        self.patience, self.min_delta = patience, min_delta
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'best_validation': None, 'best_unseen_cer': None, 'previous': None, 'deterioration_streak': 0}

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.partial');tmp.write_text(json.dumps(self.state, indent=2));tmp.replace(self.path)

    def validation(self, step, train_loss, val_loss, checkpoint):
        if not all(math.isfinite(x) for x in (train_loss, val_loss)): raise ValueError('Nonfinite loss')
        best = self.state['best_validation'];previous = self.state['previous']
        improved = best is None or val_loss < best['score']
        if improved: self.state['best_validation'] = {'step':step, 'score':val_loss, 'checkpoint':checkpoint}
        worse = previous and val_loss > previous['val_loss'] + self.min_delta and train_loss < previous['train_loss']
        self.state['deterioration_streak'] = self.state['deterioration_streak'] + 1 if worse else 0
        self.state['previous'] = {'step':step, 'train_loss':train_loss, 'val_loss':val_loss}
        self.save()
        return {'best_validation_updated':improved, 'stop':bool(self.patience and self.state['deterioration_streak'] >= self.patience), 'deterioration_streak':self.state['deterioration_streak']}

    def unseen(self, step, cer, checkpoint, *, complete):
        if not complete or cer is None or not math.isfinite(cer): return False
        best = self.state['best_unseen_cer']
        improved = best is None or cer < best['score']
        if improved:
            self.state['best_unseen_cer'] = {'step':step,'score':cer,'checkpoint':checkpoint,'candidate_only':True}
            self.save()
        return improved

def initialize_comparison(model, seed):
    """Identical shared-layer initialization across frontend vocabulary sizes.

    Call on CPU, only for a FRESH comparison. Never use on restored weights.
    Each leaf has its own stable seed, so changing the text embedding shape
    cannot shift every later layer's random initialization.
    """
    import hashlib
    import torch
    if model.device.type != 'cpu': raise ValueError('Initialize comparison before moving model to GPU')
    with torch.random.fork_rng(devices=[]):
        for name, module in model.named_modules():
            if hasattr(module, 'reset_parameters') and not list(module.children()):
                derived=int.from_bytes(hashlib.sha256(f'{seed}:{name}'.encode()).digest()[:8],'big') % (2**63)
                torch.manual_seed(derived);module.reset_parameters()
