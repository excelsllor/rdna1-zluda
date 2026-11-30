#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""check_meta.py -- bit-exact cross-check of the QB-66u-T 16-byte metadata record.

Packs 8 12-bit fields (f = s6 | b6<<6) with the host rule of qb66t.cu
(qb66t_pack_meta: bit 12*g of the 96-bit word {y,z,w}) and reads them back with
the device rule (qb66t_field: dword/shift + v_alignbit semantics, 0xFFF mask).
Also checks that field g really lands on the same byte offset the shipped
row-major QB-66u uses ((3*g)>>1, shift 4 for odd g) and that ds/db survive as
fp16 in .x.
"""
import random
import struct


def pack(s6, b6, ds_bits, db_bits):
    w = [0, 0, 0]
    for g in range(8):
        f = (s6[g] & 63) | ((b6[g] & 63) << 6)
        bit = 12 * g
        dw, sh = bit >> 5, bit & 31
        w[dw] |= (f << sh) & 0xFFFFFFFF
        if sh > 20:
            w[dw + 1] |= f >> (32 - sh)
    return (ds_bits | (db_bits << 16)) & 0xFFFFFFFF, w[0], w[1], w[2]


def field(m, g):
    """exact transcription of qb66t_field()"""
    P = [m[1], m[2], m[3], m[0]]
    bit = 12 * g
    dw, sh = bit >> 5, bit & 31
    if sh == 0:
        v = P[dw]
    else:
        v = ((P[dw] >> sh) | (P[dw + 1] << (32 - sh))) & 0xFFFFFFFF
    return v & 0xFFF


def row_major_bytes(s6, b6, ds_bits, db_bits):
    """the shipped row-major QB-66u: 12-byte block, field at byte (3*g)>>1, sh 4"""
    blk = bytearray(12)
    for g in range(8):
        f = (s6[g] & 63) | ((b6[g] & 63) << 6)
        byte, sh = (3 * g) >> 1, (g & 1) * 4
        v = f << sh
        for i in range(3):
            if byte + i < 12:
                blk[byte + i] |= (v >> (8 * i)) & 0xFF
    return bytes(blk)


def main():
    random.seed(66)
    bad = 0
    for trial in range(2000):
        s6 = [random.randrange(64) for _ in range(8)]
        b6 = [random.randrange(64) for _ in range(8)]
        ds, db = 0x1234, 0xABCD          # arbitrary fp16 bit patterns
        m = pack(s6, b6, ds, db)
        # 1) device extraction == packed values
        for g in range(8):
            got = field(m, g)
            want = (s6[g] & 63) | ((b6[g] & 63) << 6)
            if got != want:
                print("FIELD MISMATCH g=%d got %03x want %03x" % (g, got, want))
                bad += 1
        # 2) .x holds the ds/db half2
        if (m[0] & 0xFFFF) != ds or (m[0] >> 16) != db:
            print("DS/DB MISMATCH")
            bad += 1
        # 3) the 96-bit word is byte-identical to the shipped 12-byte block
        got_bytes = struct.pack("<III", m[1], m[2], m[3])
        want_bytes = row_major_bytes(s6, b6, ds, db)
        if got_bytes != want_bytes:
            print("BYTES MISMATCH trial %d" % trial)
            print("  got ", got_bytes.hex())
            print("  want", want_bytes.hex())
            bad += 1
        if bad > 3:
            break
    print("trials=2000 mismatches=%d -> %s" % (bad, "OK" if bad == 0 else "FAIL"))

    # worst-case values (all 63 / all 0) for the head/tail fields
    for s6, b6 in (([63] * 8, [63] * 8), ([0] * 8, [0] * 8), ([63] * 8, [0] * 8)):
        m = pack(s6, b6, 0, 0)
        ok = all(field(m, g) == ((s6[g] & 63) | ((b6[g] & 63) << 6)) for g in range(8))
        print("edge s6=%s b6=%s -> %s" % (s6[0], b6[0], "OK" if ok else "FAIL"))


if __name__ == "__main__":
    main()
