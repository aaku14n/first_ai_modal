"""Shared metrics for custom generators and externally supplied baseline WAVs."""
from collections import Counter
from .monitoring import speech_scores, normalized


def repetition_stats(frames):
    """Codec-frame repetition is a symptom proxy, not repeated spoken words."""
    tokens = [tuple(int(v) for v in frame) for frame in frames]
    n = len(tokens)
    adjacent = sum(a == b for a, b in zip(tokens, tokens[1:]))
    trigrams = [tuple(tokens[i:i+3]) for i in range(max(0,n-2))]
    repeated = sum(v-1 for v in Counter(trigrams).values())
    return {'adjacent_frame_repeat_pct':100*adjacent/(n-1) if n>1 else 0.0,
            'repeated_frame_trigram_pct':100*repeated/len(trigrams) if trigrams else 0.0}


def score_all_prompts(samples, transcribe):
    """Visit EVERY unseen prompt. Missing audio/ASR errors remain explicit, never pass."""
    out = []
    for source in samples:
        s = dict(source)
        if s.get('category') != 'unseen':
            out.append(s);continue
        try:
            s['recognized'] = transcribe(s)
            if s['recognized'] is None: raise ValueError('Transcriber returned no result')
            s['evaluation_status'] = 'checked'
            scores = speech_scores([s]);s.update(scores)
        except Exception as exc:
            s['recognized'] = None
            s['evaluation_status'] = 'error'
            s['evaluation_error'] = type(exc).__name__
        out.append(s)
    unseen = [s for s in out if s.get('category') == 'unseen']
    checked = [s for s in unseen if s.get('evaluation_status') == 'checked']
    metrics = speech_scores(checked)
    metrics.update(planned_prompts=len(unseen), checked_prompts=len(checked), failed_checks=len(unseen)-len(checked))
    complete = bool(unseen) and len(checked) == len(unseen)
    passed = complete and all(normalized(s['expected']) == normalized(s['recognized']) for s in checked)
    return {'samples':out,'metrics':metrics,'complete':complete,'all_unseen_matched':passed}
