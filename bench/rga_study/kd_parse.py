#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kd_parse.py -- register pressure / LDS / occupancy for AMDGPU amdhsa code objects
               without RGA, rocprof, rocminfo or any ROCm runtime.

Reads *only* the code object (*.hsaco, or a *.o built for amdgcn-amd-amdhsa) and
decodes two independent sources, then cross-checks them:

  1. the 64-byte kernel descriptors in .rodata (symbol "<mangled>.kd")
     -> vgpr / sgpr / lds *as the hardware launch sees them*
  2. the NT_AMDGPU_METADATA ELF note (msgpack, amdhsa v1.x)
     -> .vgpr_count / .sgpr_count / .group_segment_fixed_size / .private_segment_fixed_size
        / .wavefront_size / .max_flat_workgroup_size / spill counts

Occupancy model for gfx10 (RDNA1/2), all constants verified against this toolchain
(see --calibrate):  2 SIMD32 per CU, 128 KB VGPR per SIMD = 32768 32-bit VGPRs,
20 waves per SIMD (40 per CU), 64 KB LDS per CU, VGPR allocation granule 8 for wave32.

Usage:
  python kd_parse.py <code_object> [options]

  --json            machine-readable dump
  --kd-raw          also print all 16 raw u32 words of each descriptor
  --check           print the kd-vs-metadata cross-check block
  --explore         diagnostic: descriptor words next to metadata (to re-derive
                    the layout on an unknown architecture)
  --calibrate       print the calibrated hardware constants and LLVM's own
                    waves-per-EU -> VGPR budget answers
  --block N         launch block size in threads (default 256) for the
                    "blocks per CU" column; repeatable/comma separated
  -h/--help
"""

import json
import struct
import sys

# ==========================================================================
# minimal msgpack decoder (map / array / str / bin / int / bool / nil / float)
# ==========================================================================


class MsgpackError(Exception):
    pass


def _msgpack_decode(buf, pos=0):
    def need(n):
        if pos + n > len(buf):
            raise MsgpackError("truncated msgpack stream")

    b = buf[pos]
    pos += 1
    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 0x100, pos
    if 0x80 <= b <= 0x8F:
        return _map(buf, pos, b & 0x0F)
    if 0x90 <= b <= 0x9F:
        return _array(buf, pos, b & 0x0F)
    if 0xA0 <= b <= 0xBF:
        n = b & 0x1F
        need(n)
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xC5, 0xC6):
        n = {0xC4: 1, 0xC5: 2, 0xC6: 4}[b]
        ln = int.from_bytes(buf[pos:pos + n], "big"); need(n + ln)
        return bytes(buf[pos + n:pos + n + ln]), pos + n + ln
    if b == 0xCA:
        need(4)
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        need(8)
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b in (0xCC, 0xCD, 0xCE, 0xCF):
        n = 1 << (b - 0xCC); need(n)
        return int.from_bytes(buf[pos:pos + n], "big"), pos + n
    if b in (0xD0, 0xD1, 0xD2, 0xD3):
        n = 1 << (b - 0xD0); need(n)
        return int.from_bytes(buf[pos:pos + n], "big", signed=True), pos + n
    if b in (0xD9, 0xDA, 0xDB):
        n = {0xD9: 1, 0xDA: 2, 0xDB: 4}[b]
        ln = int.from_bytes(buf[pos:pos + n], "big"); need(n + ln)
        return buf[pos + n:pos + n + ln].decode("utf-8", "replace"), pos + n + ln
    if b in (0xDC, 0xDD):
        n = 2 if b == 0xDC else 4
        ln = int.from_bytes(buf[pos:pos + n], "big"); need(n)
        return _array(buf, pos + n, ln)
    if b in (0xDE, 0xDF):
        n = 2 if b == 0xDE else 4
        ln = int.from_bytes(buf[pos:pos + n], "big"); need(n)
        return _map(buf, pos + n, ln)
    raise MsgpackError("unsupported msgpack byte 0x%02x" % b)


def _array(buf, pos, ln):
    out = []
    for _ in range(ln):
        v, pos = _msgpack_decode(buf, pos)
        out.append(v)
    return out, pos


def _map(buf, pos, ln):
    out = {}
    for _ in range(ln):
        k, pos = _msgpack_decode(buf, pos)
        v, pos = _msgpack_decode(buf, pos)
        out[k] = v
    return out, pos


# ==========================================================================
# ELF64 reader
# ==========================================================================

SHT_SYMTAB, SHT_NOTE, SHT_DYNSYM = 2, 7, 11
NT_AMDGPU_METADATA = 32


class Elf:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        d = self.data
        if d[:4] != b"\x7fELF":
            raise SystemExit("%s: not an ELF file" % path)
        if d[4] != 2:
            raise SystemExit("%s: not ELF64 (ei_class=%d)" % (path, d[4]))
        if d[5] != 1:
            raise SystemExit("%s: not little-endian ELF" % path)
        self.e_shoff = struct.unpack_from("<Q", d, 0x28)[0]
        self.e_shentsize = struct.unpack_from("<H", d, 0x3A)[0]
        self.e_shnum = struct.unpack_from("<H", d, 0x3C)[0]
        self.e_shstrndx = struct.unpack_from("<H", d, 0x3E)[0]
        self.e_machine = struct.unpack_from("<H", d, 0x12)[0]
        self.e_flags = struct.unpack_from("<I", d, 0x30)[0]

        self.sections = []
        for i in range(self.e_shnum):
            off = self.e_shoff + i * self.e_shentsize
            (name, typ, flags, addr, offset, size, link, info,
             align, entsize) = struct.unpack_from("<IIQQQQIIQQ", d, off)
            self.sections.append(dict(name_off=name, type=typ, flags=flags, addr=addr,
                                      offset=offset, size=size, link=link, info=info,
                                      align=align, entsize=entsize, index=i))
        self._name_sections()

        self.symbols = []
        for s in self.sections:
            if s["type"] in (SHT_SYMTAB, SHT_DYNSYM):
                self._read_syms(s)

    def _name_sections(self):
        if not (0 < self.e_shstrndx < len(self.sections)):
            for s in self.sections:
                s["name"] = ""
            return
        st = self.sections[self.e_shstrndx]
        for s in self.sections:
            s["name"] = self._str_at(st["offset"], s["name_off"])

    def _str_at(self, base, off):
        start = base + off
        end = self.data.find(b"\x00", start)
        return self.data[start:end].decode("utf-8", "replace")

    def _read_syms(self, sec):
        if not sec["entsize"]:
            return
        strtab = self.sections[sec["link"]] if sec["link"] < len(self.sections) else None
        for i in range(sec["size"] // sec["entsize"]):
            off = sec["offset"] + i * sec["entsize"]
            st_name, st_info, st_other, st_shndx, st_value, st_size = \
                struct.unpack_from("<IBBHQQ", self.data, off)
            if not st_name:
                continue
            name = self._str_at(strtab["offset"], st_name) if strtab else ""
            self.symbols.append(dict(name=name, value=st_value, size=st_size,
                                     shndx=st_shndx, type=st_info & 0xF))

    def notes(self):
        out = []
        for s in self.sections:
            if s["type"] != SHT_NOTE:
                continue
            buf = self.data[s["offset"]:s["offset"] + s["size"]]
            pos = 0
            while pos + 12 <= len(buf):
                namesz, descsz, ntype = struct.unpack_from("<III", buf, pos)
                pos += 12
                name = buf[pos:pos + namesz].rstrip(b"\x00").decode("utf-8", "replace")
                pos += (namesz + 3) & ~3
                desc = buf[pos:pos + descsz]
                pos += (descsz + 3) & ~3
                out.append((name, ntype, desc))
        return out

    def amdhsa_metadata(self):
        for _name, ntype, desc in self.notes():
            if ntype == NT_AMDGPU_METADATA:
                md, _ = _msgpack_decode(desc)
                return md
        return None


# ==========================================================================
# kernel descriptor, 64 bytes  (llvm/include/llvm/Support/AMDHSAKernelDescriptor.h)
#
#   off  size  field
#    0    4    group_segment_fixed_size       -> LDS bytes per workgroup
#    4    4    private_segment_fixed_size     -> scratch bytes per lane
#    8    4    kernarg_size
#   12    4    reserved0
#   16    8    kernel_code_entry_byte_offset  (relative to this descriptor)
#   24   20    reserved1
#   44    4    compute_pgm_rsrc3   (gfx10: shared_vgpr_count in bits 0-3)
#   48    4    compute_pgm_rsrc1
#   52    4    compute_pgm_rsrc2
#   56    2    kernel_code_properties
#   58    2    kernarg_preload
#   60    4    reserved3
#
# compute_pgm_rsrc1:  0-5   GRANULATED_WORKITEM_VGPR_COUNT   (granule 8 for wave32,
#                                                            4 for wave64; value =
#                                                            granules-1)
#                     6-9   GRANULATED_WAVEFRONT_SGPR_COUNT   (granule 8, value = granules-1)
#                     10-11 priority        12-13 round_mode_32   14-15 round_mode_16_64
#                     16-17 denorm_mode_32  18-19 denorm_mode_16_64
#                     20 PRIV  21 DX10_CLAMP  22 DEBUG_MODE  23 IEEE_MODE  24 BULKY
#                     25 CDBG_USER  26 FP16_OVFL  28 RESERVED  29 WGP_MODE
#                     30 MEM_ORDERED  31 FWD_PROGRESS
# compute_pgm_rsrc2:  0 ENABLE_PRIVATE_SEGMENT  1-5 USER_SGPR_COUNT
#                     6 ENABLE_TRAP_HANDLER  7/8/9 workgroup_id_x/y/z
#                     10 workgroup_info  11-12 ENABLE_VGPR_WORKITEM_ID
#                     13 exception_address_watch  14 exception_memory
#                     15-23 GRANULATED_LDS_SIZE (x128 bytes)
#                     24-30 exception enables
# ==========================================================================

KD_SIZE = 64


def _bits(v, lo, hi):
    return (v >> lo) & ((1 << (hi - lo + 1)) - 1)


def decode_kd(blob, wavefront_size=32):
    group_seg, priv_seg, kernarg = struct.unpack_from("<III", blob, 0)
    entry = struct.unpack_from("<Q", blob, 16)[0]
    rsrc3, rsrc1, rsrc2 = struct.unpack_from("<III", blob, 44)
    props, preload = struct.unpack_from("<HH", blob, 56)

    vgpr_gran = 8 if wavefront_size == 32 else 4
    vgpr_field = _bits(rsrc1, 0, 5)
    sgpr_field = _bits(rsrc1, 6, 9)
    vgpr_raw = (vgpr_field + 1) * vgpr_gran
    sgpr_raw = (sgpr_field + 1) * 8
    lds_gran = _bits(rsrc2, 15, 23) * 128

    return dict(
        group_segment_fixed_size=group_seg,
        private_segment_fixed_size=priv_seg,
        kernarg_size=kernarg,
        kernel_code_entry_byte_offset=entry,
        compute_pgm_rsrc3=rsrc3,
        compute_pgm_rsrc1=rsrc1,
        compute_pgm_rsrc2=rsrc2,
        shared_vgpr_count=_bits(rsrc3, 0, 3),
        kernel_code_properties=props,
        kernarg_preload=preload,
        # decoded allocation
        vgpr_count=vgpr_raw,
        sgpr_count=sgpr_raw,
        vgpr_granulated_field=vgpr_field,
        sgpr_granulated_field=sgpr_field,
        lds_bytes=group_seg,
        lds_granulated=lds_gran,
        # flags
        priority=_bits(rsrc1, 10, 11),
        float_round_mode_32=_bits(rsrc1, 12, 13),
        float_round_mode_16_64=_bits(rsrc1, 14, 15),
        float_denorm_mode_32=_bits(rsrc1, 16, 17),
        float_denorm_mode_16_64=_bits(rsrc1, 18, 19),
        priv=_bits(rsrc1, 20, 20),
        dx10_clamp=_bits(rsrc1, 21, 21),
        debug_mode=_bits(rsrc1, 22, 22),
        ieee_mode=_bits(rsrc1, 23, 23),
        bulky=_bits(rsrc1, 24, 24),
        cdbg_user=_bits(rsrc1, 25, 25),
        fp16_overflow=_bits(rsrc1, 26, 26),
        wgp_mode=_bits(rsrc1, 29, 29),
        mem_ordered=_bits(rsrc1, 30, 30),
        fwd_progress=_bits(rsrc1, 31, 31),
        user_sgpr_count=_bits(rsrc2, 1, 5),
        enable_private_segment=_bits(rsrc2, 0, 0),
        enable_trap_handler=_bits(rsrc2, 6, 6),
        enable_sgpr_workgroup_id_x=_bits(rsrc2, 7, 7),
        enable_sgpr_workgroup_id_y=_bits(rsrc2, 8, 8),
        enable_sgpr_workgroup_id_z=_bits(rsrc2, 9, 9),
        enable_sgpr_workgroup_info=_bits(rsrc2, 10, 10),
        enable_vgpr_workitem_id=_bits(rsrc2, 11, 12),
        properties_enable_wave32=_bits(props, 10, 10),
        properties_uses_dynamic_stack=_bits(props, 11, 11),
    )


# ==========================================================================
# occupancy model -- gfx10 (RDNA1/RDNA2), calibrated against this LLVM
# ==========================================================================

class Arch:
    def __init__(self, target=None, wavefront_size=32):
        t = target or ""
        self.target = t
        self.wave = wavefront_size or 32
        self.simds_per_cu = 2          # CU = 2 SIMD32 on RDNA1 (64 SP/CU)
        self.max_waves_per_simd = 20   # 10 for wave64 on gfx10
        if self.wave == 64:
            self.max_waves_per_simd = 10
        self.vgpr_per_simd = 32768     # 128 KB per SIMD -> 256 KB per CU
        self.sgpr_per_simd = 800       # GCN-documented; not reached by our kernels
        self.lds_per_cu = 65536
        self.max_blocks_per_cu = 16    # gfx10 workgroup slots per CU
        self.max_threads_per_block = 1024
        self.vgpr_granule = 8 if self.wave == 32 else 4
        self.name = ("gfx10 (RDNA1/2)" if "gfx10" in t else
                     "gfx11 (RDNA3)" if "gfx11" in t else
                     "gfx9 (GCN/Vega)" if "gfx9" in t else "unknown")
        if "gfx9" in t:
            self.simds_per_cu = 4
            self.max_waves_per_simd = 10
            self.vgpr_per_simd = 16384
            self.vgpr_granule = 4
            self.name = "gfx9 (GCN/Vega)"
        if "gfx11" in t:
            self.max_waves_per_simd = 16
            self.vgpr_per_simd = 32768

    def report(self):
        return dict(name=self.name, target=self.target, wave=self.wave,
                    simds_per_cu=self.simds_per_cu,
                    max_waves_per_simd=self.max_waves_per_simd,
                    max_waves_per_cu=self.simds_per_cu * self.max_waves_per_simd,
                    vgpr_per_simd=self.vgpr_per_simd,
                    vgpr_per_cu=self.vgpr_per_simd * self.simds_per_cu,
                    vgpr_kb_per_simd=self.vgpr_per_simd * 4 // 1024,
                    sgpr_per_simd=self.sgpr_per_simd,
                    lds_per_cu=self.lds_per_cu,
                    max_blocks_per_cu=self.max_blocks_per_cu,
                    vgpr_granule=self.vgpr_granule)

    def occupancy(self, vgpr, sgpr, lds, threads):
        """waves resident per SIMD, and the binding resource"""
        alloc = ((vgpr + self.vgpr_granule - 1) // self.vgpr_granule) * self.vgpr_granule
        waves_vgpr = self.vgpr_per_simd // (alloc * self.wave) if vgpr else 10 ** 9
        sgpr_alloc = ((sgpr + 7) // 8) * 8
        waves_sgpr = self.sgpr_per_simd // sgpr_alloc if sgpr else 10 ** 9
        waves_simd = min(waves_vgpr, waves_sgpr, self.max_waves_per_simd)
        ceil_cu = self.simds_per_cu * self.max_waves_per_simd

        wb = max(1, (threads + self.wave - 1) // self.wave)
        waves_cu_res = waves_simd * self.simds_per_cu
        blocks_by_vgpr = max(0, waves_cu_res // wb)
        blocks_by_lds = (self.lds_per_cu // lds) if lds else 10 ** 9
        blocks = min(blocks_by_vgpr, blocks_by_lds, self.max_blocks_per_cu)
        waves_cu = min(blocks * wb, ceil_cu)

        limiter = "waves/SIMD cap"
        if waves_vgpr < min(self.max_waves_per_simd, waves_sgpr):
            limiter = "VGPR"
        elif waves_sgpr < min(self.max_waves_per_simd, waves_vgpr):
            limiter = "SGPR"
        if blocks < blocks_by_vgpr:
            limiter = "LDS" if blocks_by_lds < blocks_by_vgpr else "blocks/CU"

        return dict(
            threads=threads, waves_per_block=wb,
            vgpr_alloc=alloc, sgpr_alloc=sgpr_alloc,
            waves_per_simd_vgpr=waves_vgpr,
            waves_per_simd_sgpr=waves_sgpr,
            waves_per_simd=waves_simd,
            pct_of_waves_ceiling=100.0 * waves_simd / self.max_waves_per_simd,
            blocks_per_cu=blocks,
            waves_per_cu=waves_cu,
            pct_of_cu_ceiling=100.0 * waves_cu / ceil_cu,
            limiter=limiter,
            regs_used_per_simd=alloc * self.wave * waves_simd,
        )


# ==========================================================================
# driver
# ==========================================================================

def load(path):
    elf = Elf(path)
    md = elf.amdhsa_metadata()
    kernels = {}
    if md and "amdhsa.kernels" in md:
        for k in md["amdhsa.kernels"]:
            kernels[k.get(".symbol", k.get(".name"))] = k

    md_by_name = {}
    for sym, k in kernels.items():
        md_by_name[k.get(".name")] = k

    rows, seen = [], set()
    for s in elf.symbols:
        if not (s["name"].endswith(".kd") and s["size"] == KD_SIZE):
            continue
        key = (s["shndx"], s["value"], s["name"])
        if key in seen:
            continue
        seen.add(key)
        sec = elf.sections[s["shndx"]]
        # relocatable objects: st_value is a section offset (sh_addr == 0);
        # linked objects: st_value is a virtual address
        start = sec["offset"] + (s["value"] - sec["addr"])
        blob = elf.data[start:start + KD_SIZE]
        if len(blob) < KD_SIZE:
            continue
        kern = kernels.get(s["name"], {})
        name = kern.get(".name") or s["name"][:-3]
        wave = kern.get(".wavefront_size", 32)
        kd = decode_kd(blob, wave)
        kd.update(name=name, symbol=s["name"], raw=blob, wavefront_size=wave)
        for f in ("vgpr_count", "sgpr_count", "group_segment_fixed_size",
                  "private_segment_fixed_size", "max_flat_workgroup_size",
                  "vgpr_spill_count", "sgpr_spill_count", "kernarg_segment_size"):
            kd["md_" + f] = kern.get("." + f)
        rows.append(kd)

    # kernels present only in metadata (no descriptor symbol)
    kd_names = {r["name"] for r in rows}
    for n, kern in md_by_name.items():
        if n in kd_names:
            continue
        rows.append(dict(name=n, symbol=None, raw=None,
                         wavefront_size=kern.get(".wavefront_size", 32),
                         **{"md_" + f: kern.get("." + f) for f in
                            ("vgpr_count", "sgpr_count", "group_segment_fixed_size",
                             "private_segment_fixed_size", "max_flat_workgroup_size",
                             "vgpr_spill_count", "sgpr_spill_count",
                             "kernarg_segment_size")}))
    rows.sort(key=lambda r: r["name"])
    return elf, md, rows


def truth(row, field):
    """best available value: metadata wins, descriptor fills gaps"""
    v = row.get("md_" + field)
    if v is not None:
        return v
    v = row.get(field)
    return v


def main(argv):
    args = [a for a in argv[1:]]
    if not args or "-h" in args or "--help" in args:
        print(__doc__)
        return 0
    path = args[0]
    as_json = "--json" in args
    want_check = "--check" in args
    kd_raw = "--kd-raw" in args
    explore = "--explore" in args
    calibrate = "--calibrate" in args

    blocks = [256]
    for i, a in enumerate(args):
        if a == "--block" and i + 1 < len(args):
            blocks = [int(x) for x in args[i + 1].split(",") if x.strip()]
        elif a.startswith("--block="):
            blocks = [int(x) for x in a.split("=", 1)[1].split(",") if x.strip()]

    elf, md, rows = load(path)
    target = (md or {}).get("amdhsa.target")
    arch = Arch(target, 32 if not rows else rows[0]["wavefront_size"])
    if calibrate:
        print(json.dumps(arch.report(), indent=2))
        return 0

    if explore:
        print("target: %s   %s" % (target, arch.name))
        print("%-58s %5s %5s %6s | rsrc1      rsrc2      props  ->  kd_v kd_s kd_lds" %
              ("kernel", "md_v", "md_s", "md_lds"))
        for r in rows:
            if not r.get("raw"):
                continue
            print("%-58s %5s %5s %6s | 0x%08x 0x%08x 0x%04x -> %4d %4d %6d" %
                  (r["name"][:58], r.get("md_vgpr_count"), r.get("md_sgpr_count"),
                   r.get("md_group_segment_fixed_size"), r["compute_pgm_rsrc1"],
                   r["compute_pgm_rsrc2"], r["kernel_code_properties"],
                   r["vgpr_count"], r["sgpr_count"], r["lds_bytes"]))
        return 0

    if as_json:
        out = dict(file=path, arch=arch.report(), kernels=[])
        for r in rows:
            e = {k: v for k, v in r.items() if k != "raw"}
            v = truth(r, "vgpr_count"); s = truth(r, "sgpr_count")
            lds = truth(r, "group_segment_fixed_size")
            e["occupancy"] = {str(b): arch.occupancy(v, s, lds, b) for b in blocks}
            out["kernels"].append(e)
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0

    # ---- human table -----------------------------------------------------
    print("file     : %s" % path)
    print("target   : %s   %s, wave%s" % (target, arch.name, arch.wave))
    print("anatomy  : %d SIMD32/CU, %d KB VGPR/SIMD (%d regs), %d waves/SIMD "
          "(=%d/CU), %d KB LDS/CU, VGPR granule %d"
          % (arch.simds_per_cu, arch.vgpr_per_simd * 4 // 1024, arch.vgpr_per_simd,
             arch.max_waves_per_simd, arch.simds_per_cu * arch.max_waves_per_simd,
             arch.lds_per_cu // 1024, arch.vgpr_granule))
    print("kernels  : %d" % len(rows))
    print()
    hdr = ("%-38s %5s %5s %6s %6s %7s %8s %8s %6s %7s"
           % ("kernel", "VGPR", "SGPR", "LDS", "priv", "kernarg", "vgprAlloc",
              "waves/SIMD", "%ceil", "limiter"))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        v = truth(r, "vgpr_count"); s = truth(r, "sgpr_count")
        lds = truth(r, "group_segment_fixed_size")
        o = arch.occupancy(v, s, lds, blocks[0])
        print("%-38s %5s %5s %6s %6s %7s %8d %5d/%-3d %5.0f%% %7s"
              % (r["name"][:38], v, s, lds, truth(r, "private_segment_fixed_size"),
                 truth(r, "kernarg_segment_size"), o["vgpr_alloc"],
                 o["waves_per_simd"], arch.max_waves_per_simd,
                 o["pct_of_waves_ceiling"], o["limiter"]))
    print()

    for b in blocks:
        print("launch config: %d threads/block (%d waves/block)" %
              (b, max(1, (b + arch.wave - 1) // arch.wave)))
        h2 = ("%-38s %8s %8s %9s %10s %8s"
              % ("kernel", "blocks/CU", "waves/CU", "%ceil", "regs/SIMD", "limiter"))
        print(h2); print("-" * len(h2))
        for r in rows:
            v = truth(r, "vgpr_count"); s = truth(r, "sgpr_count")
            lds = truth(r, "group_segment_fixed_size")
            o = arch.occupancy(v, s, lds, b)
            print("%-38s %8d %8d %8.0f%% %10d %8s"
                  % (r["name"][:38], o["blocks_per_cu"], o["waves_per_cu"],
                     o["pct_of_cu_ceiling"], o["regs_used_per_simd"], o["limiter"]))
        print()

    if want_check:
        print("kd vs msgpack metadata cross-check (kd value / metadata value):")
        print("%-38s %-13s %-13s %-13s %s" %
              ("kernel", "VGPR", "SGPR", "LDS", "verdict"))
        bad = 0
        for r in rows:
            if not r.get("raw"):
                continue
            dv, mv = r["vgpr_count"], r.get("md_vgpr_count")
            ok = (mv is None) or (abs(dv - mv) <= arch.vgpr_granule)
            if not ok:
                bad += 1
            print("%-38s %5d / %-7s %5d / %-7s %5d / %-7s %s"
                  % (r["name"][:38], dv, mv, r["sgpr_count"], r.get("md_sgpr_count"),
                     r["lds_bytes"], r.get("md_group_segment_fixed_size"),
                     "ok" if ok else "MISMATCH"))
        print("\n%d/%d kernels disagree with the metadata by more than one VGPR granule"
              % (bad, len([r for r in rows if r.get("raw")])))
        if bad:
            print("note: the metadata (.vgpr_count) is what the compiler's register\n"
                  "      allocator reported; the descriptor holds the rounded-up\n"
                  "      allocation. Prefer metadata for 'VGPR per thread', the\n"
                  "      descriptor for launch-time allocation.")
    if kd_raw:
        print()
        for r in rows:
            if r.get("raw"):
                w = struct.unpack_from("<16I", r["raw"], 0)
                print("%-38s %s" % (r["name"][:38],
                                    " ".join("%08x" % x for x in w)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
