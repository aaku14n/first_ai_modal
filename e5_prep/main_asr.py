"""Run GPU speech scoring in a clean process with the CUDA libraries provided by PyTorch."""
import os
import subprocess
import sys
from pathlib import Path


def score_cuda(folder):
    import site
    libs = [str(p) for root in site.getsitepackages() for p in Path(root).glob("nvidia/*/lib") if p.is_dir()]
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    errors = []
    for search in dict.fromkeys([":".join(libs + [existing]).strip(":"), existing]):
        run = subprocess.run([sys.executable, "-m", "e5_prep.main_asr", str(folder)],
                             env={**os.environ, "LD_LIBRARY_PATH": search},
                             capture_output=True, text=True, timeout=900)
        if run.returncode == 0:
            return
        errors.append((run.stderr or "CUDA scoring process exited " + str(run.returncode))[-1800:])
    raise RuntimeError("Whisper CUDA scoring failed " + errors[-1])


if __name__ == "__main__":
    from e4_cloud.speech import model
    from flat_rasa.e4_benchmark import score
    score(Path(sys.argv[1]), model())
