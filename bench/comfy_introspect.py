import json
import os
import subprocess
import time
import urllib.request

REPO = r"G:\zluda"
log = open(os.path.join(os.environ["TEMP"], "comfy_introspect.log"), "wb")
proc = subprocess.Popen(["cmd", "/c", os.path.join(REPO, "comfy-zluda-nodes.cmd")],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
info = None
for _ in range(120):
    time.sleep(5)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/object_info", timeout=60) as r:
            info = json.loads(r.read().decode())
        break
    except Exception:
        if proc.poll() is not None:
            break
if info:
    names = sorted(info.keys())
    gguf = [n for n in names if "gguf" in n.lower()]
    flux = [n for n in names if any(k in n.lower() for k in ("flux2k", "ultraflux", "f2k"))]
    print("GGUF nodes:", gguf, flush=True)
    print("Flux2K/UltraFlux nodes:", flux, flush=True)
    for n in gguf[:6]:
        d = info[n]
        req = d.get("input", {})
        print(f"\n== {n} ==\n required:", list(req.get("required", {}).keys()),
              "\n optional:", list(req.get("optional", {}).keys()),
              "\n output:", d.get("output"), flush=True)
        for k, v in req.get("required", {}).items():
            print("   ", k, "->", str(v)[:160], flush=True)
    # sampler / latent / vae node availability
    for n in ("VAELoader", "EmptyLatentImage", "KSampler", "CLIPTextEncode", "VAEDecode", "SaveImage"):
        print(n, "present:", n in info, flush=True)
subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
time.sleep(2)
print("done", flush=True)
