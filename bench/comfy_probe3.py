import json
import os
import subprocess
import sys
import time
import urllib.request

REPO = r"G:\zluda"
log_path = os.path.join(os.environ["TEMP"], "comfy_nodes.log")
log = open(log_path, "wb")
launcher = os.environ.get("COMFY_LAUNCHER", "comfy-zluda.cmd")
proc = subprocess.Popen(["cmd", "/c", os.path.join(REPO, launcher)],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
up = False
stats = None
start = time.time()
for i in range(120):  # up to 10 minutes
    time.sleep(5)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=3) as r:
            stats = json.loads(r.read().decode())
        up = True
        break
    except Exception:
        if proc.poll() is not None:
            break
print("comfy up:", up, "after", round(time.time() - start, 1), "s; rc:", proc.poll(), flush=True)
if up:
    print("stats:", json.dumps(stats)[:400], flush=True)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=60) as r:
            info = json.loads(r.read().decode())
        names = sorted(info.keys())
        print("nodes:", len(names), flush=True)
        interesting = [n for n in names if any(k in n.lower() for k in
                                               ("gguf", "flux", "unet", "clip", "vae", "sampler", "attention"))]
        print("interesting nodes:", interesting[:25], flush=True)
    except Exception as exc:  # noqa: BLE001
        print("object_info failed:", type(exc).__name__, str(exc)[:160], flush=True)
subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
time.sleep(2)
print("done", flush=True)
