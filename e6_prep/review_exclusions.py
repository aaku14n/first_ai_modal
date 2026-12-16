"""Separate, authenticated index of rejected source and padded recordings."""

from .plan import ROOT, read, save, encode, sha, table
from e5_prep.approved import DEST, KEY, local_credentials
from e5_prep.storage import GCS, Vault, secret
import os, sys, re


def rejection_list(q):
    denied = []
    for event in q.log:
        if event["decision"] != "reject":
            continue
        row = q.held[event["number"]]
        k = row["clip_id"]
        if k in q.rows or q.skip.get(k) != "reject" or row["source_sha256"] != event["source_sha256"]:
            raise ValueError("Incorrect rejection membership")
        denied.append(
            dict(
                number=row["number"],
                clip_id=k,
                source_id=row["source"],
                source_sha256=row["source_sha256"],
                audio_sha256=row["staged_audio_sha256"],
                decision_sha256=sha(encode(event)),
                training_ready=False,
            )
        )
    if len({x["clip_id"] for x in denied}) != len(denied) or len(denied) != q.status()["rejected"]:
        raise ValueError("Rejection count changed")
    return dict(source=q.loc.name, clips=denied)


def enforce(rows, index):
    ids = {e["clip_id"] for e in index["clips"]}
    hashes = {e[k] for e in index["clips"] for k in ("audio_sha256", "source_sha256")}
    for r in rows:
        if r.get("split") == "excluded":
            continue
        if any(
            r.get(k) in ids for k in ("clip_id", "original_clip_id", "legacy_clip_id", "parent_clip_id")
        ) or any(
            r.get(k) in hashes
            for k in ("source_sha256", "audio_sha256", "original_audio_sha256", "staged_audio_sha256")
        ):
            raise ValueError("User-rejected recording cannot enter a training release")


def check_saved(rows, report):
    path = ROOT / "rejected"
    names = set()
    for file in path.glob("*/verified.json"):
        receipt = read(file)
        body = read(file.parent / "rejected.json")
        if sha(encode(body)) != receipt["sha256"]:
            raise ValueError("Exclusions changed")
        enforce(rows, body)
        names.add(receipt["sha256"])
    if report.get("review_exclusions") and report["review_exclusions"]["sha256"] not in names:
        raise ValueError("Include the verified exclusion list with this delivery")


def publish(q):
    denied = rejection_list(q)
    enforce(read(q.loc / "batch14-18/index.json"), denied)
    enforce(
        [dict(clip_id=k, source_sha256=d["source"], audio_sha256=d["audio"]) for k, d in q.rows.items()],
        denied,
    )
    folder = ROOT / "rejected" / q.loc.name
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "rejected.json"
    if path.exists() and read(path) != denied:
        raise ValueError("Previous exclusion list changed")
    save(path, denied)
    table(folder / "rejected.csv", denied["clips"], list(denied["clips"][0]))
    local_credentials()
    vault = Vault(GCS(), DEST, secret(KEY))
    ref = vault.save("rejected/scraped-hi/" + q.loc.name + "/excluded-" + sha(encode(denied)), denied)
    if vault.checked(ref) != encode(denied):
        raise ValueError("Rejection verification failed")
    save(folder / "verified.json", ref)
    print("Verified encrypted exclusions", len(denied["clips"]), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    from .review_stream import FinalQueue

    if not re.fullmatch("[a-f0-9]{12}", sys.argv[1]):
        raise ValueError()
    publish(FinalQueue(ROOT / "quality" / sys.argv[1]))
