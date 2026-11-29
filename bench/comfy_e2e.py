import json
import os
import subprocess
import time
import urllib.request

REPO = r"G:\zluda"
API = "http://127.0.0.1:8188"
log = open(os.path.join(os.environ["TEMP"], "comfy_e2e.log"), "wb")
proc = subprocess.Popen(["cmd", "/c", os.path.join(REPO, "comfy-zluda-nodes.cmd")],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)


def get(path):
    with urllib.request.urlopen(API + path, timeout=60) as r:
        return json.loads(r.read().decode())


info = None
for _ in range(120):
    time.sleep(5)
    try:
        info = get("/object_info")
        print("server up", flush=True)
        break
    except Exception:
        if proc.poll() is not None:
            break

result = {"status": "unknown"}
if info:
    def options(node, field):
        try:
            d = info[node]["input"]["required"][field]
            for item in d:
                if isinstance(item, dict) and "options" in item:
                    return item["options"]
                if isinstance(item, list):
                    return item
        except Exception:
            return []
        return []

    def pick(options_list, keys, default=None):
        for k in keys:
            for o in options_list:
                if k in str(o).lower():
                    return o
        return options_list[0] if options_list else default

    unet = pick(options("PRO_UnetLoaderGGUF", "unet_name"),
                ["unstableRevolutionF2K", "f2k", "flux"],
                "unstableRevolutionF2K_AlphaF2K4BQ51.gguf")
    clip = pick(options("CLIPLoaderGGUF", "clip_name"),
                ["qwen3-vl-4b-heretic-q4_k_m", "qwen3vl", "qwen"], None)
    clip_types = options("CLIPLoaderGGUF", "type")
    clip_type = pick(clip_types, ["flux2", "flux", "qwen"], "flux2")
    vae = pick(options("VAELoader", "vae_name"), ["flux2-vae", "flux2", "flux"], None)
    print("chosen:", unet, clip, clip_type, vae, flush=True)

    graph = {
        "10": {"class_type": "PRO_UnetLoaderGGUF", "inputs": {"unet_name": unet}},
        "11": {"class_type": "CLIPLoaderGGUF", "inputs": {"clip_name": clip, "type": clip_type}},
        "12": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "13": {"class_type": "CLIPTextEncode",
               "inputs": {"text": "a simple red apple on a table", "clip": ["11", 0]}},
        "14": {"class_type": "CLIPTextEncode",
               "inputs": {"text": "blurry, low quality", "clip": ["11", 0]}},
        "15": {"class_type": "EmptyLatentImage",
               "inputs": {"width": 704, "height": 704, "batch_size": 1}},
        "16": {"class_type": "KSampler",
               "inputs": {"model": ["10", 0], "positive": ["13", 0],
                          "negative": ["14", 0], "latent_image": ["15", 0],
                          "seed": 12345, "steps": 4, "cfg": 1.0,
                          "sampler_name": "euler", "scheduler": "normal",
                          "denoise": 1.0}},
        "17": {"class_type": "VAEDecode",
               "inputs": {"samples": ["16", 0], "vae": ["12", 0]}},
        "18": {"class_type": "SaveImage",
               "inputs": {"filename_prefix": "zluda_audit", "images": ["17", 0]}},
    }
    req = urllib.request.Request(API + "/prompt",
                                 data=json.dumps({"prompt": graph}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = json.loads(r.read().decode())
        pid = resp.get("prompt_id")
        print("queued:", resp, flush=True)
        result["prompt_id"] = pid
        done = False
        start = time.time()
        last_report = 0
        while time.time() - start < 1500:
            time.sleep(15)
            if time.time() - last_report > 60:
                last_report = time.time()
                try:
                    sz = os.path.getsize(os.path.join(os.environ["TEMP"], "comfy_e2e.log"))
                except Exception:
                    sz = -1
                print("waiting...", round(time.time() - start), "s, log bytes:", sz, flush=True)
            try:
                hist = get(f"/history/{pid}")
            except Exception:
                continue
            if pid in hist:
                h = hist[pid]
                done = True
                result["history"] = {k: str(h.get(k))[:1200] for k in
                                     ("status", "outputs")}
                print("history status:", str(h.get("status"))[:500], flush=True)
                print("outputs:", str(h.get("outputs"))[:600], flush=True)
                break
        result["completed"] = done
    except Exception as exc:  # noqa: BLE001
        body = ""
        try:
            body = exc.read().decode()[:800]
        except Exception:
            pass
        result["error"] = f"{type(exc).__name__}: {exc} {body}"
        print("prompt error:", result["error"], flush=True)

probe_log = os.path.join(os.environ["TEMP"], "comfy_e2e_result.json")
with open(probe_log, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
print("result saved:", probe_log, flush=True)
subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
time.sleep(2)
print("done", flush=True)
