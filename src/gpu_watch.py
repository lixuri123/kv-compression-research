"""Read-only checks. Never change another job, the GPU clocks or the power limit."""
import os
import subprocess
import time
from contextlib import contextmanager
import threading
import _thread


def ask(idx, flag):
    return subprocess.check_output(
        ["nvidia-smi", "-i", str(idx), "--query-" + flag, "--format=csv,noheader,nounits"],
        text=True, timeout=20
    ).strip()


def foreign(idx):
    lines = ask(idx, "compute-apps=pid").splitlines()
    return any(pid.strip() != str(os.getpid()) for pid in lines if pid.strip())


def yield_if_shared():
    idx = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        if not foreign(idx):
            return
    except Exception as exc:
        print(time.ctime(), "GPU monitor not available", str(exc), flush=True)
    print(time.ctime(), "Releasing shared GPU", idx, flush=True)
    raise SystemExit(75)


@contextmanager
def exclusive_load(interval=1.0):
    """Yield this worker if another process appears during a long weight transfer.

    This scope is strictly before any experiment writes. The watcher interrupts
    the current Python process only. It does not signal any other owner.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("model loading must run on the main thread")
    yield_if_shared()
    index=os.environ["CUDA_VISIBLE_DEVICES"]
    stop=threading.Event()
    overlap=threading.Event()

    def check():
        while not stop.wait(interval):
            try: shared=foreign(index)
            except (OSError,subprocess.SubprocessError):
                # Main thread rechecks before using the model.
                continue
            if shared and not stop.is_set():
                overlap.set()
                _thread.interrupt_main()
                return

    watcher=threading.Thread(target=check,daemon=True)
    watcher.start()
    try:
        yield
    except (KeyboardInterrupt,Exception):
        if not overlap.is_set():
            # A second allocation can fail before the next watcher tick.
            yield_if_shared()
            raise
    finally:
        stop.set()
        watcher.join(timeout=2)
        if overlap.is_set():
            print(time.ctime(),"Releasing GPU during model load",index,flush=True)
            raise SystemExit(75)
    yield_if_shared()


def available(devices):
    query = ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,temperature.gpu,utilization.gpu,uuid",
             "--format=csv,noheader,nounits"]
    output = subprocess.check_output(query, text=True, timeout=20)
    result = {}
    for line in output.splitlines():
        fields = line.split(",")
        index, used, total, temp, util = map(int, fields[:5])
        if index in devices and total >= 74000 and used < 1000 and temp <= 78 and util < 10:
            result[index] = fields[5].strip()
    return result

