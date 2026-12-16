"""Time a complete raw-text /stream POST on the GPU host, through receipt of PCM payload 1."""
import base64
import http.client
import json
import statistics
import threading
import time
from http.server import HTTPServer
from pathlib import Path

from streaming_tts.stream_http import stream_handler


def request(port, text, seed):
    body = json.dumps({"text": text, "seed": seed}, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        start = time.perf_counter_ns()
        conn.request("POST", "/stream", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError("Stream rejected")
        headers = time.perf_counter_ns()
        chunks = []
        done = False
        for line in resp:
            received = time.perf_counter_ns()
            event = json.loads(line)
            if event["type"] == "done":
                assert event["frames"] == len(chunks)
                done = True
                break
            pcm = base64.b64decode(event["pcm16"], validate=True)
            decoded = time.perf_counter_ns()
            assert event["type"] == "audio" and event["sequence"] == len(chunks)+1 and pcm and len(pcm)%2==0
            if not chunks:
                first = dict(headers_ms=(headers-start)/1e6,
                             first_payload_ms=(received-start)/1e6,
                             first_pcm_ready_ms=(decoded-start)/1e6,
                             first_bytes=len(pcm),
                             chunk_audio_ms=1000*len(pcm)/2/event["sample_rate"])
            chunks.append((received-start)/1e6)
        if not done or not chunks:
            raise RuntimeError("Incomplete stream")
        return dict(**first, frames=len(chunks),
                    next_chunk_gap_ms=chunks[1]-chunks[0] if len(chunks)>1 else None,
                    longest_gap_ms=max((b-a for a,b in zip(chunks,chunks[1:])), default=0))
    finally:
        conn.close()


def check(probe, notify):
    import numpy as np
    import torch
    from e4_cloud.store import digest
    from streaming_tts.codec import MimiCodec
    from streaming_tts.e5_playback import output_frame
    from .e5_audible import idle
    from .e5_model import StreamingModel, HalfPositionStop
    from .e5_punct import tokenize
    from .e5_stream_eval import words
    from .train_e5 import load_checkpoint
    from .e4_device import initialize
    initialize(314159)
    device = torch.cuda.get_device_name(0)
    assert "A40" in device and len(probe["texts"])==15
    path = Path(probe["weights"])
    assert digest(path)==probe["source"]
    state=load_checkpoint(path)
    arm=state["arm"]
    assert arm==probe["arm"] and state["epoch"]==probe["epoch"]
    vocab=state["vocab"]
    spec=state["info"]["model"]
    m=StreamingModel(len(vocab),arm,width=spec["width"],depth=spec["depth"])
    m.load_state_dict(state["model"],strict=True)
    del state
    m.eval().cuda()
    m.first_temperature=0.6
    m.stop_policy=HalfPositionStop
    codec=MimiCodec(Path("artifacts/mimi/receipt.json"),device="cuda",codebooks=m.books)

    @torch.inference_mode()
    def synthesize(req):
        row=tokenize(req["text"],vocab)
        parts=words(row["phone_ids"])
        source=((w,i+1==len(parts)) for i,w in enumerate(parts))
        frames=(f for f,*_ in m.stream(source,seed=req["seed"],sentence_type=row["sentence_type"]))
        for x in codec.decode_frames(frames):
            yield output_frame(x) if arm=="e5-base" else x

    results=[]
    with HTTPServer(("127.0.0.1",0),stream_handler(synthesize)) as server:
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            port=server.server_port
            notify(stage="warmup")
            cold=request(port, "आज मौसम कैसा है?",314159)
            for n in range(3):
                util=idle()
                for i,t in enumerate(probe["texts"]):
                    if i%5==0:
                        notify(stage="api", repeat=n+1, done=len(results))
                    item=request(port,t,314159+i)
                    results.append(dict(index=i,repeat=n+1,idle_gpu_pct=util,**item))
        finally:
            server.shutdown()
            thread.join()
    def stats(field):
        v=[r[field] for r in results]
        return dict(mean=statistics.mean(v),p50=statistics.median(v),p95=float(np.percentile(v,95)),min=min(v),max=max(v))
    summary={k:stats(k) for k in ("first_payload_ms","first_pcm_ready_ms","headers_ms","longest_gap_ms")}
    notify(stage="complete",device=device,source=probe["source"],epoch=probe["epoch"],arm=arm,
           cold=cold,summary=summary,requests=results)

