# Voice Lab · Hindi Mimi 8 · Round 5

This branch preserves the source for comparing **Default** and **Melody 5** on the same four held-out Hindi prompts. Use this commit as the baseline for the next experiment. Both versions use recorded timing and predicted energy. This comparison tests melody under controlled timing.

## Run settings

- The split had 74,918 training clips, 727 validation clips and four listening prompts across a corpus of 377 speakers.
- The model delayed codebooks 2–8 by one 80 ms step and realigned them before decoding. It used speaker-normalized pitch and energy features across thirds of each phoneme.
- Training used dropout 0.2, AdamW weight decay 0.05, 40 warm-up steps and cosine decay from 0.0001 to 0.00001 over ten rounds. Evaluation used exponential moving average weights.
- The round 5 comparison used update 23,415. Validation code loss was 3.4661.
- The separate pitch predictor used frozen round 2 features and 64 pitch bins plus an unvoiced class. Melody 5 reused draw 5 with seed 88005. Pooled character error rates on these four prompts were 12.87% for Default and 12.13% for Melody 5. These scores measure transcription, and four prompts are too few to establish a general quality gain.

## Source map

The [experiment folder](artifacts/voice-root-cause/try32-syspin-context/prosody8/) contains the following stages.

| Stage | Files |
| --- | --- |
| Mimi model and training | `model.py`, `train10.py`, `optimization.py`, `features.py` |
| Pitch preparation and training | `catpack.py`, `catlabels.py`, `catpitch.py`, `cattrain.py` |
| Draw selection and round 5 rendering | `catgen.py`, `render_r5.py` |
| Transfer, decoding, scoring and packaging | `pull_r5.py`, `decode_r5.py`, `cer_r5.py`, `package_r5.py` |

The existing [Voice Lab dashboard](voice_lab/) uses `voice_lab/start`.

## Local checks

From the repository root in the Voice Lab Python environment, run

```sh
D=artifacts/voice-root-cause/try32-syspin-context/prosody8
python "$D/schedule_test.py"
python "$D/test_pauses.py"
```

## External requirements

This is a source snapshot. Recordings, annotations, token archives, generated samples, model weights and credentials are stored outside Git. Exact playback regeneration requires the original round 5 state as `resume10.pt`, the pitch checkpoint and saved draws including `melody-catstats.json` and `melody-r4-draw5.json`. A later round's rolling checkpoint cannot substitute for round 5.

The worker scripts assume the existing private registry, local manifests, the external `emotion_studio` RunPod client and the staged worker directory. The snapshot keeps only the legacy pilot bindings used by that integration. Set `R2_BUCKET` and `R2_ENDPOINT_URL` in the environment and supply credentials privately. The local Mimi decoder expects `artifacts/mimi/tokenizer-e351c8d8-checkpoint125.safetensors`.
