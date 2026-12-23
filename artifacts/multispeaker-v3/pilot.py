"""RunPod binding used by mfa_link. The MFA experiment is separate."""
import json, sys
from pathlib import Path
from types import SimpleNamespace
from dotenv import load_dotenv
from e4_cloud.control import IMAGE, GPU

studio=Path(__file__).resolve().parents[3]/'emotion_studio'
sys.path.extend([str(studio/'backend/src'),str(studio/'backend/.venv/lib/python3.12/site-packages')])
load_dotenv(studio/'.env')
from emotion_clips.core.runpod import RunPod

p=RunPod()
h=SimpleNamespace(IMAGE=IMAGE,GPU=GPU,POINTER=Path(__file__).resolve().parent/'host'/'host.json')
def read(path):
    return json.loads(Path(path).read_bytes())
