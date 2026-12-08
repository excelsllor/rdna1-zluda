"""ComfyUI custom node: enable the im2col conv3d path at startup.

The patch lives in D:\ComfiV2\bench\conv3d_patch.py so the same file is used by the benchmark and by
ComfyUI. Measured on this card: the real VAE 3x3x3 conv (21x576x448, 160->160, fp16) drops from
18.4 s in MIOpen to 3.2 s, and 21x144x448 from 18.45 s to 0.77 s (24x). Small volumes are left to
MIOpen because there it is already fast.

Disable without deleting anything: set CONV3D_IM2COL=0 in the environment before starting ComfyUI.
"""
import os
import sys

_bench = r'D:\ComfiV2\bench'
if _bench not in sys.path:
    sys.path.insert(0, _bench)

try:
    import conv3d_patch  # noqa: F401  (patches torch.nn.functional.conv3d on import)
    print(f'[conv3d_fast] im2col conv3d enabled (CONV3D_IM2COL={os.environ.get("CONV3D_IM2COL", "1")})')
except Exception as _exc:  # never break ComfyUI startup over an optional speed patch
    print(f'[conv3d_fast] not enabled: {_exc}')

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}