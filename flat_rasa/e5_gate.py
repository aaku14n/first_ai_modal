"""Evidence-based launch checks, shared by the packer, launcher and trainer."""

from .e5_data import digest, read
from .e5_plan import ARMS, ROUNDS, architecture


def configure(root):
    report = read(root / "device-check.json")
    if report["source"] != digest(root / "source.json") or "A40" not in report["device"]:
        raise ValueError("Wrong benchmark source or device")
    entries = report["latency"]
    if not {(192, 4), (256, 4), (320, 4)} <= {(r["width"], r["depth"]) for r in entries}:
        raise ValueError("Incomplete width sweep")
    options = [r for r in entries if len(r["clips"]) == 15 and r["p95_ms"] <= 50 and r["rtf"] <= 0.4]
    if not options:
        raise ValueError("Latency limits missed")
    winner = max(options, key=lambda r: (r["depth"], r["width"]))
    if (winner["width"], winner["depth"]) != (report["width"], report["depth"]):
        raise ValueError("Incorrect width selection")
    ARMS["e5-main"] = architecture(8, winner["width"], winner["depth"])
    return report


def holds(root, selected=None):
    if selected is not None and selected not in ARMS:
        raise ValueError("Unknown run")
    audit = read(root / "audit.json")
    missing = []
    if not audit["test_text_checked"]:
        missing.append("reserved test text overlap")
    if not audit.get("test_assets_checked"):
        missing.append("20 reserved test audio and code checks")
    if audit["long_internal_pct"] < 60:
        missing.append("internal punctuation coverage")
    if audit["validation_g2p_exact"] != 120:
        missing.append("validation frontend")
    if not (root / "review.json").exists():
        missing.append("review")
    else:
        r = read(root / "review.json")
        if (
            r["source"] != audit["files"]["source.json"]
            or r["timing_failure_pct"] > 3
            or r["examples_checked"] != 5
            or r["listening_pass"] < 18
        ):
            missing.append("review checks")
    if not (root / "device-check.json").exists():
        missing.append("RunPod width sweep and Test A")
    else:
        device = configure(root)
        if selected != "e5-base" and (
            not device.get("memorization", {}).get("passed") or device["memorization"]["exact"] != 16
        ):
            missing.append("Test A")
    for arm, spec in ARMS.items():
        if selected and selected != arm:
            continue
        path = root / (arm + "-preflight.json")
        if not path.exists():
            missing.append(arm + " preflight")
            continue
        check = read(path)
        if (
            check["source"] != audit["files"]["source.json"]
            or check["width"] != spec["width"]
            or check["depth"] != spec["depth"]
            or len(check["cache_probes"]) != 3
            or check["schedule_rounds_verified"] != ROUNDS
        ):
            missing.append(arm + " architecture preflight")
    return missing


def enforce(root, selected=None):
    missing = holds(root, selected)
    if missing:
        raise ValueError("Pending " + ", ".join(missing))
