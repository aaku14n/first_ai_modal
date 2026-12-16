"""Return superseded pending bundles to protected review storage, retaining their original encryption context."""

import os, sys, re
from .review_stream import FinalQueue, PREFIX, submit, watch
from .plan import read, save, ROOT
from e5_prep.main_stage import cloud


def targets(q):
    if (q.folder / "active.json").exists() or set(q.done) != set(q.rows):
        raise ValueError("Wait for full results")
    if any(not v.get("regenerated") for v in q.done.values()):
        raise ValueError("Missing codes")
    old = {}
    for k, d in q.existing.items():
        if "hold" not in q.done[k]:
            continue
        r = q.rows[k]
        if (
            r["name"] != d["name"]
            or r["decision"] != d["decision"]
            or r["batch"] != 19
            or not re.fullmatch(re.escape(PREFIX) + r"batch-0019/[0-9a-f]{64}\.pending", r["name"])
        ):
            raise ValueError("Unrecognized previous object")
        old[k] = d
    return old


def move_held(q, b):
    prior = targets(q)
    if b.name != "voice-emotion":
        raise ValueError()
    log = q.folder / "superseded.json"
    proof = read(log) if log.exists() else {}
    for k, ref in prior.items():
        src = ref["name"] + ".enc"
        dest = q.home + "superseded/" + str(ref["generation"]) + "-" + src.rsplit("/", 1)[-1]
        original = b.get_blob(src)
        backup = b.get_blob(dest)
        if original and (
            int(original.generation) != ref["generation"]
            or original.size != ref["size"]
            or original.md5_hash != ref["md5"]
        ):
            raise ValueError("Previous candidate has already changed")
        if not backup:
            if not original:
                raise ValueError("No previous version")
            b.copy_blob(
                original,
                b,
                dest,
                preserve_acl=False,
                if_generation_match=0,
                if_source_generation_match=ref["generation"],
            )
            backup = b.get_blob(dest)
        if (
            not backup
            or backup.size != ref["size"]
            or backup.md5_hash != ref["md5"]
            or (original and original.crc32c != backup.crc32c)
        ):
            raise ValueError("Review copy verification")
        proof[k] = dict(path=dest, generation=int(backup.generation), original=ref, reason=q.done[k]["hold"])
        save(log, proof)
        # Only unpublish the pinned pending version after the protected copy has verified.
        if original:
            original.delete(if_generation_match=ref["generation"])
        if b.get_blob(src):
            raise ValueError("Pending version still present")
        print("Verified prior version in review", q.rows[k]["review"]["number"], flush=True)
    return proof


def reconcile(q):
    b, p = cloud()
    proof = move_held(q, b)
    updates = [k for k in proof if q.done[k].get("hold") == "prior_alignment_differs"]
    print("Revised alignment replacements", len(updates), flush=True)
    if not updates:
        return
    # A generation-specific archive permits a create-only upload of freshly validated timing.
    save(q.folder / "initial-recheck.json", q.done)
    q.timing_replacement = all(q.done[k]["regenerated"] == q.rows[k]["codes"] for k in updates)
    for k in updates:
        q.rows[k]["regeneration_receipt"] = q.done[k]["regenerated"]
        del q.done[k]
        q.rows[k]["existing"] = None
    watch(q, b, p, submit(q, b, p))


if __name__ == "__main__":
    os.umask(0o077)
    if not re.fullmatch("[a-f0-9]{12}", sys.argv[1]):
        raise ValueError()
    reconcile(FinalQueue(ROOT / "quality" / sys.argv[1]))
