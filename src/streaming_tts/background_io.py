"""Coalesced progress publishing; no checkpoint or model access from this thread."""
import shutil
import tempfile
import threading
from pathlib import Path


class ProgressPublisher:
    """One pending upload per log. Latest snapshot wins; full local JSONL stays authoritative."""
    def __init__(self, publish):
        self.publish=publish
        self.condition=threading.Condition()
        self.pending={}
        self.closed=False
        self.failures=0
        self.last_error=None
        self.thread=threading.Thread(target=self._run,name='progress-publisher',daemon=True)
        self.thread.start()

    def submit(self,path,root):
        path,root=Path(path),Path(root)
        with self.condition:
            if self.closed: raise RuntimeError('Publisher closed')
            self.pending[str(path)]=(path,root)
            self.condition.notify()

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending or self.closed)
                if not self.pending:return
                _,(path,root)=self.pending.popitem()
            try:
                # Only this snapshot is transferred. The training process retains the live log.
                with tempfile.TemporaryDirectory(prefix='tts-progress-') as temp:
                    snapshot=Path(temp)/path.relative_to(root)
                    snapshot.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(path,snapshot)
                    # Strip a partial append; the next snapshot includes the completed event.
                    content=snapshot.read_bytes()
                    if content and not content.endswith(b'\n'):
                        snapshot.write_bytes(content[:content.rfind(b'\n')+1])
                    self.publish(snapshot,Path(temp))
                self.last_error=None
            except Exception as exc:
                self.failures+=1
                self.last_error=type(exc).__name__

    def close(self,timeout=5):
        with self.condition:self.closed=True;self.condition.notify_all()
        self.thread.join(timeout)
        return not self.thread.is_alive()
