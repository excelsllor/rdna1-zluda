import json
import pathlib
import re

R = pathlib.Path(r"D:\Ai_Progs\Zluda\bench\tensile_regress")
rows = []
for j in sorted((R / "runs").glob("b*.json")):
    d = json.loads(j.read_text())
    for job in d["jobs"]:
        if "duration_s" not in job:
            continue
        log = R / "logs" / (job["label"] + ".log")
        txt = re.sub(r"\x1b\[[0-9;]*m", "", log.read_text(errors="replace")) if log.exists() else ""
        rb = len(re.findall(r"(?m)^rocblas_(?:gemm|sgemm)", txt))
        ppl = re.findall(r"Final estimate: PPL = ([0-9.]+)", txt)
        bench = re.findall(r"\|\s+pp512\s+\|\s+([0-9.]+)", txt)
        rows.append((job["label"], job.get("tests_passed"), job.get("n_fail"), job.get("rc"),
                     job.get("duration_s"), rb, ppl[0] if ppl else "", bench[0] if bench else ""))
print(f"{'label':34} {'tests':12} {'fail':4} {'rc':3} {'s':6} {'blas':5} {'ppl':9} {'pp512':8}")
for r in rows:
    print(f"{r[0]:34} {str(r[1]):12} {str(r[2]):4} {str(r[3]):3} {str(r[4]):6} {r[5]:<5} {r[6]:9} {r[7]:8}")
