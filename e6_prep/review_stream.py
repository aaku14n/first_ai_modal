"""Incremental review controller. Only decision metadata and receipts touch the Mac."""

import base64, json, os, sys, time, secrets, re
from datetime import timedelta
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from e4_cloud.store import digest, pack
from e5_prep.gpu_stage import BASE as MODELS
from e5_prep.main_stage import cloud
from e5_prep.storage import encode, secret, sha
from .review_rows import review_rows, review_set
from types import SimpleNamespace
from .plan import ROOT, OLD, read, save, sentence
from .launch import files
from .combined_review import combine
from .shared_pool import IDENTITY
from .batch_cloud import seal, clear

CHECK = {
    "long_phone",
    "short_fraction",
    "uncertain_start",
    "phonemes",
    "g2p_disagreement",
    "missing_alignment",
    "codes_missing",
}
WORDS = {"transcript_review", "transcript_reject", "verify_edge_words"}
PREFIX = "GPU_POC/streaming-tts/training-ready/"


class Queue:
    final = False

    def __init__(self, loc):
        self.loc = loc
        rows, rev = review_rows(loc)
        self.page = SimpleNamespace(rows=rows, rev=rev, path=loc / "held-feedback.json")
        source, summary = combine(loc)
        self.held = {r["number"]: r for r in source if r["decision"] == "hold"}
        prior = read(loc / "batch14-18/index.json")
        assert len(prior) == 5000 and {r["clip_id"] for r in prior} == {
            r["clip_id"] for r in source if r["decision"] == "candidate"
        }
        assert self.held.keys() == self.page.rows.keys() and len(self.held) == 1570
        protected = read(ROOT / "held-out.json")
        self.block = {sentence(r["text"]) for r in protected}
        self.block.update(
            sentence(r["text_original"])
            for r in read(OLD / "source.json")["rows"] + read(OLD.parent / "reserved-local/source.json")
        )
        self.block.update(sentence(r["text"]) for r in source if r["decision"] == "candidate")
        self.seen = {r["audio_sha256"] for r in prior}
        self.refs = read(loc / "receipts.json")["objects"]
        self.home = read(loc / "finished.json")["root"]
        self.folder = loc / ("final-review" if self.final else "live-review")
        self.folder.mkdir(mode=0o700, exist_ok=True)
        self.done = read(self.folder / "verified.json") if (self.folder / "verified.json").exists() else {}
        self.reopened = set(review_set(loc, read(self.page.path)))
        if self.final:
            self.existing = {
                k: v for k, v in read(loc / "live-review/verified.json").items() if "generation" in v
            }
            self.reopened = set()
        self.log = []
        self.rows = {}
        self.skip = {}
        self.sync()

    def sync(self):
        events = [v for v in read(self.page.path) if v["number"] not in getattr(self, "reopened", ())]
        if self.final:
            numbers = review_set(self.loc, events)
            changes = read(self.loc / "review-corrections.json")
            replacements = {x["number"]: x for x in changes}
            if len(replacements) != len(changes) or set(numbers) != set(replacements) or len(events) != 1570:
                raise ValueError("Incomplete corrections")
            events = [replacements.get(v["number"], v) for v in events]
        if events[: len(self.log)] != self.log:
            raise ValueError("Decision history changed")
        for v in events[len(self.log) :]:
            n = v["number"]
            r = self.held[n]
            k = r["clip_id"]
            action = v["decision"]
            text = {"approve": r["text"], "whisper": r["heard"], "reject": None}[action]
            if (
                k in self.rows
                or k in self.skip
                or v["clip_id"] != ("'" + k if k.lstrip().startswith(("=", "+", "-", "@")) else k)
                or v["revision"] != self.page.rev
                or v["source_sha256"] != r["source_sha256"]
                or v["selected_text"] != text
                or v["flags"] != r["flags"]
                or v["requires_realign"] != (action == "whisper" and text != r["text"])
            ):
                raise ValueError("Changed feedback")
            flags = set(r["flags"].split("|"))
            other = flags - CHECK - WORDS - IDENTITY
            if action == "reject":
                self.skip[k] = "reject"
            elif other and not self.final:
                self.skip[k] = "|".join(sorted(other))
            elif not self.final and (
                r["speakers_detected"] != 1 or r["overlap_s"] != 0 or (r["speech_s"] or 0) < 0.5
            ):
                self.skip[k] = "voice_check"
            elif sentence(text) in self.block or r["staged_audio_sha256"] in self.seen:
                self.skip[k] = "duplicate_or_heldout"
            else:
                if r["speakers_detected"] != 1 or r["overlap_s"] != 0 or (r["speech_s"] or 0) < 0.5:
                    other.add("voice_check")
                batch = 19 + sum(not row.get("independent") for row in self.rows.values()) // 1000
                section = Path(r["staged_section"]).stem
                if (
                    not re.fullmatch("padded-[0-9]{3}", section)
                    or r["staged_generation"] != self.refs[section]["generation"]
                ):
                    raise ValueError("section drift")
                self.rows[k] = dict(
                    id=k,
                    independent=sorted(other),
                    existing=self.existing.get(k) if self.final else None,
                    batch=batch,
                    name=PREFIX + f"batch-{batch:04d}/" + sha(k.encode()) + ".pending",
                    section=section,
                    review=v,
                    decision=sha(encode(v)),
                    supplied=r["text"],
                    flags=sorted(flags),
                    recheck=bool(flags & CHECK),
                    source=r["source_sha256"],
                    audio=r["staged_audio_sha256"],
                    samples=r["staged_samples"],
                    codes=r["staged_code_sha256"],
                    speech=r["speech_s"],
                    label=r["speaker"],
                    voice=r["voice_receipt"],
                    audited=False,
                    identity=sorted(flags & IDENTITY),
                    style=r["style"],
                    gender=r["gender"],
                    source_id=r["source"],
                )
                self.block.add(sentence(text))
                self.seen.add(r["staged_audio_sha256"])
        if self.final and (
            not set(self.existing) <= set(self.rows)
            or any(
                self.rows[k]["decision"] != v["decision"] or self.rows[k]["name"] != v["name"]
                for k, v in self.existing.items()
            )
        ):
            raise ValueError("Previous upload differs")
        self.log = events
        for k, obj in self.done.items():
            if self.rows[k]["decision"] != obj["decision"] or self.rows[k]["name"] != obj["name"]:
                raise ValueError("receipt changed")

    def status(self):
        return dict(
            decisions=len(self.log),
            rejected=sum(v == "reject" for v in self.skip.values()),
            independent_holds=sum(v != "reject" for v in self.skip.values()),
            queue=len(self.rows) - len(self.done),
            verified=sum("generation" in v for v in self.done.values()),
            realign_holds=sum("hold" in v for v in self.done.values()),
        )

    def report(self):
        save(self.folder / "summary.json", self.status())
        save(self.folder / "independent-holds.json", self.skip)
        save(self.folder / "selection.json", self.rows)
        print(self.status(), flush=True)


def link(b, name, gen=None, write=False, create=False):
    return b.blob(name).generate_signed_url(
        version="v4",
        method="PUT" if write else "GET",
        expiration=timedelta(hours=2),
        generation=str(gen) if gen else None,
        headers={"x-goog-if-generation-match": "0"} if create else None,
        content_type="application/octet-stream" if write else None,
    )


def submit(q, b, p):
    from e4_cloud.control import GPU, IMAGE

    w = q.folder
    if b.name != "voice-emotion" or (w / "active.json").exists() or (ROOT / "quality/active.json").exists():
        raise ValueError("Concurrent run")
    quote = next(
        x
        for x in p.request("GET", "/catalog/gpus?include=AVAILABILITY&product=POD")["gpus"]
        if x["id"] == GPU and x["secure"] and x["price"]["secure"] <= 0.59
    )
    src = read(ROOT / "job.after-review.json")
    asset = read(MODELS / "models.json")
    run = secrets.token_hex(6)
    folder = w / run
    folder.mkdir(mode=0o700)
    name = "tts-e6-review-" + run
    home = q.home + "reviews/" + run + "/"
    key = secrets.token_bytes(32)
    (folder / "key").write_bytes(key)
    cfg = dict(
        vocab=src["vocab"],
        codec=src["codec"],
        median=read(ROOT / "pilot-after-review.json")["pilot_median"],
        punctuation=src["profile"]["punctuation"],
        models=link(b, asset["name"], asset["generation"]),
        digest=asset["sha"],
        status=link(b, home + "status.enc", write=True),
        queue=link(b, home + "queue.enc"),
        sections={},
    )
    for n, ref in q.refs.items():
        if re.fullmatch("padded-[0-9]{3}", n):
            cfg["sections"][n] = dict(url=link(b, q.home + n + ".enc", ref["generation"]), sha=ref["sha256"])
    assert len(cfg["sections"]) == 66
    paths = files() + [Path("e6_prep/review_cloud.py"), Path("e6_prep/batch_cloud.py")]
    for path in paths:
        compile(path.read_bytes(), str(path), "exec")
    job = folder / "job.enc"
    attachments = []
    if getattr(q, "timing_replacement", False):
        model = Path("artifacts/syspin-hi-f-10h-e4/combined/aligner.pt")
        cfg["timing_replacement"] = digest(model)
        cfg.pop("models")
        attachments.append(("assets/aligner.pt", model))
    pack(job, "input/job", key, [(x, x) for x in paths] + attachments + [("private.json", encode(cfg))])
    blob = b.blob(home + "job.enc")
    blob.upload_from_filename(str(job), if_generation_match=0, checksum="crc32c", timeout=120)
    if sha(blob.download_as_bytes(if_generation_match=blob.generation)) != digest(job):
        raise ValueError("package verification")
    startup = (
        Path("e4_cloud/bootstrap.py")
        .read_text()
        .replace("e4_cloud.worker", "e6_prep.review_cloud")
        .replace("while True:\n            time.sleep(60)", "time.sleep(12)")
    )
    payload = dict(
        name=name,
        image=IMAGE,
        cloud="SECURE",
        disk=45,
        entrypoint=["python", "-c", startup],
        cmd=[],
        ports=[],
        restarts=dict(policy="NEVER", terminateOnExit=True),
        gpu=dict(id=GPU, count=1, minCudaVersion="12.8", minRamPerGpu=31),
        env=dict(
            E4_BUNDLE=link(b, blob.name, blob.generation),
            E4_SHA=digest(job),
            E4_KEY=base64.b64encode(key).decode(),
            E6_MODEL_KEY=base64.b64encode(secret(MODELS / "key")).decode(),
            INPUT_KEY=base64.b64encode(secret(q.loc / "key")).decode(),
            OUTPUT_KEY=base64.b64encode(secret(q.loc / "batch14-18/key")).decode(),
            OMP_NUM_THREADS="3",
        ),
    )
    if cfg.get("timing_replacement"):
        payload["env"].pop("E6_MODEL_KEY")
    meta = dict(name=name, run=run, root=home, started=time.time(), hourly=quote["price"]["secure"])
    with (w / "active.json").open("xb") as f:
        f.write(encode(meta))
    try:
        pod = p.create(payload)
    except Exception:
        pod = p.find(name)
        if not pod:
            (w / "active.json").rename(folder / "rejected.json")
            raise RuntimeError("Allocation rejected") from None
    if pod["name"] != name:
        raise ValueError("Pod mismatch")
    meta["id"] = pod["id"]
    save(w / "active.json", meta)
    print("Review worker", pod.get("status"), meta["hourly"], flush=True)
    return meta


def watch(q, b, p, meta):
    w = q.folder
    home = meta["root"]
    folder = w / meta["run"]
    cipher = AESGCM(secret(folder / "key"))
    sent = {}
    start_done = set(q.done)
    last = None
    stamp = 0.0
    generation = None
    phase = None
    finished = False
    try:
        while time.time() - meta["started"] < 3600:
            q.sync()
            if last != len(q.log) or time.monotonic() - stamp > 40:
                for k, d in q.rows.items():
                    if k in sent or k in start_done:
                        continue
                    name = d["name"] + ".enc"
                    if d.get("independent"):
                        sent[k] = d
                    elif d.get("existing"):
                        sent[k] = dict(d, read=link(b, name, d["existing"]["generation"]))
                    else:
                        sent[k] = dict(d, read=link(b, name), put=link(b, name, write=True, create=True))
                packet = encode(
                    dict(rows=sent, close=len(q.log) + len(q.reopened) == 1570, expires=time.time() + 180)
                )
                body = seal(cipher, "queue", packet)
                obj = b.blob(home + "queue.enc")
                obj.upload_from_string(body, checksum="crc32c", timeout=30)
                if obj.download_as_bytes(if_generation_match=obj.generation) != body:
                    raise ValueError("queue verification")
                stamp = time.monotonic()
                last = len(q.log)
                q.report()
            obj = b.get_blob(home + "status.enc", timeout=15)
            if obj and obj.generation != generation:
                from google.api_core.exceptions import PreconditionFailed, NotFound

                try:
                    raw = obj.download_as_bytes(if_generation_match=obj.generation)
                except (PreconditionFailed, NotFound):
                    continue
                current = json.loads(clear(cipher, "status", raw))
                generation = obj.generation
                if current["phase"] != phase:
                    phase = current["phase"]
                    print("Worker", phase, current.get("error", ""), current.get("lines", ""), flush=True)
                save(folder / "status.json", current)
                for k, r in current["results"].items():
                    if k in q.done:
                        continue
                    d = sent[k]
                    if "hold" not in r:
                        receipt = b.get_blob(d["name"] + ".enc", timeout=20)
                        if not receipt or receipt.size != r["size"] or receipt.md5_hash != r["md5"]:
                            raise ValueError("Upload changed")
                        r = dict(r, generation=int(receipt.generation))
                    q.done[k] = dict(r, decision=d["decision"], name=d["name"])
                save(w / "verified.json", q.done)
                q.report()
                if phase in ("failed", "complete"):
                    finished = phase == "complete"
                    break
            if not obj and time.time() - meta["started"] > 450:
                break
            time.sleep(2)
    finally:
        for i in range(40):
            try:
                if not p.get(meta["id"]):
                    save(folder / "released.json", dict(verified=True, time=time.time()))
                    (w / "active.json").rename(folder / "finished.json")
                    print("A40 off", flush=True)
                    break
                if i % 6 == 0:
                    p.terminate(meta["id"], meta["name"])
            except Exception:
                pass
            time.sleep(3)
        else:
            raise RuntimeError("Confirm shutdown")
    if not finished or (len(q.log) + len(q.reopened) == 1570 and q.status()["queue"]):
        raise RuntimeError("Worker not complete")


class FinalQueue(Queue):
    final = True


if __name__ == "__main__":
    os.umask(0o077)
    if not re.fullmatch("[a-f0-9]{12}", sys.argv[1]):
        raise ValueError()
    q = (FinalQueue if "--final" in sys.argv else Queue)(ROOT / "quality" / sys.argv[1])
    if "--reprocess" in sys.argv:
        if (q.folder / "active.json").exists():
            raise ValueError("Concurrent worker")
        backup = q.folder / ("before-reprocess-" + sha(encode(q.done)) + ".json")
        if not backup.exists():
            save(backup, q.done)
        q.done = {k: v for k, v in q.done.items() if "generation" in v}
    q.report()
    if "--start" in sys.argv and q.status()["queue"]:
        b, p = cloud()
        watch(q, b, p, submit(q, b, p))
    elif "--resume" in sys.argv:
        b, p = cloud()
        watch(q, b, p, read(q.folder / "active.json"))
