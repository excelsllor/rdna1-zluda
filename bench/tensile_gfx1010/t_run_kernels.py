import sys, io, contextlib
sys.argv = ["t_kernels.py"]
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(open("t_kernels.py").read())
open("kernels.txt","w",encoding="utf-8").write(buf.getvalue())
print("ok", len(buf.getvalue()))
