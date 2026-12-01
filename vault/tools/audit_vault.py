# -*- coding: utf-8 -*-
"""Audit vault/ against EXPERIMENTS_RDNA1.md.

Exit codes:  0 -- clean,  2 -- losses / broken links / stale vault / broken schema,
             1 -- audit could not run (missing file, bad state).

Run it directly or through vault\\tools\\check.cmd (before commit) or
vault\\tools\\rebuild.cmd (after the journal changed).
"""
import io
import json
import os
import re
import sys

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, TOOLS)

import vault_core as H          # noqa: E402

STATE = os.path.join(TOOLS, ".vault_state.json")
ARCHIVE_REL = os.path.join("95 Архив", "Журнал (исходный).md")
ARCHIVE_NAME = "Журнал (исходный).md"
SKIP_DIRS = {"tools"}           # vault/tools is machinery, not notes

# Journal rows written before docs/JOURNAL_RULES.md and missing the 4th column.
# These are warnings forever; any OTHER row with != 4 columns is an error.
# key = (date, first 44 chars of the "what was done" cell, no bold markers)
KNOWN_3COL = [
    ("2026-11-29", "Transfer end-to-end: NO-GO как замена tuned "),
    ("2026-11-29", "B6: найдены две вещи, ломавшие все прежние с"),
    ("2026-11-30", "RQ4: собственный формат под RDNA1 — спека ут"),
    ("2026-11-30", "Куда встраивать RQ4-ядро: в cuBLAS-шим нельз"),
    ("2026-11-30", "B7/RQ4: разбор дизайна закончен — вердикт от"),
    ("2026-11-30", "Форматная ветка закрыта: 4.5 bpw достижим то"),
    ("2026-11-30", "QB-семейство закрыто: метаданные Q4_K — 6-би"),
    ("2026-12-01", "Проверены две вещи по префиллу: `rate.cu` за"),
]


def read(p):
    return io.open(p, encoding="utf-8", newline="").read()


def note_files():
    """All .md notes of the vault (recursively), minus vault/tools/."""
    out = []
    for dirpath, dirnames, names in os.walk(H.VAULT):
        rel_dir = os.path.relpath(dirpath, H.VAULT).replace("\\", "/")
        if rel_dir.split("/")[0] in SKIP_DIRS:
            continue
        for n in sorted(names):
            if n.endswith(".md"):
                out.append(os.path.join(dirpath, n))
    return sorted(out)


def norm(s):
    s = s.replace("\\|", "|").replace("|", " ")
    return re.sub(r"\s+", " ", s).strip()


def main():
    problems = []
    warnings = []

    if not os.path.isfile(H.SRC):
        print("FATAL: source not found: %s" % H.SRC)
        return 1
    files = note_files()
    if not files:
        print("FATAL: no notes found in %s" % H.VAULT)
        return 1

    note90 = os.path.join(H.VAULT, "90 Журнал (хронология).md")
    if not os.path.isfile(note90):
        print("FATAL: %s missing" % note90)
        return 1

    texts = {p: read(p) for p in files}
    corpus = norm("\n".join(texts.values()))
    noarch = norm("\n".join(t for p, t in texts.items() if os.path.basename(p) != ARCHIVE_NAME))

    print("=== VAULT AUDIT ===")
    print("source : %s" % os.path.basename(H.SRC))
    print("         %d bytes, %d lines, sha256 %s" % (H.SRC_BYTES, H.SRC_LINES, H.SRC_SHA))
    print("notes  : %d .md files (vault/tools excluded)" % len(files))

    # ---- 1. staleness -----------------------------------------------------
    print("\n[1] staleness (journal changed but vault not rebuilt?)")
    state = None
    if os.path.isfile(STATE):
        try:
            state = json.loads(read(STATE))
        except Exception as exc:                                  # noqa: BLE001
            problems.append("state file unreadable: %s" % exc)
    if state is None:
        problems.append("no vault/tools/.vault_state.json -- run rebuild.cmd")
        print("    STATE: MISSING")
    else:
        if state.get("source_sha256") != H.SRC_SHA:
            problems.append("journal changed since the vault was built "
                            "(state sha %s... != source %s...)"
                            % (str(state.get("source_sha256"))[:12], H.SRC_SHA[:12]))
            print("    STATE: STALE -> run rebuild.cmd")
        else:
            print("    STATE: ok (built from this exact source)")

    # ---- 2. archive -------------------------------------------------------
    print("\n[2] archive is a byte copy of the journal")
    arch = os.path.join(H.VAULT, ARCHIVE_REL)
    if not os.path.isfile(arch):
        problems.append("archive missing: %s" % ARCHIVE_REL)
        print("    ARCHIVE: MISSING")
    else:
        import hashlib
        sha_arch = hashlib.sha256(io.open(arch, "rb").read()).hexdigest()
        if sha_arch != H.SRC_SHA:
            problems.append("archive differs from source (sha256 mismatch)")
            print("    ARCHIVE: DIFFERS  %s" % sha_arch)
        else:
            print("    ARCHIVE: identical  %s" % sha_arch)

    # ---- 3. journal records ----------------------------------------------
    print("\n[3] journal records: source rows == note 90 subsections")
    rows = H.journal_rows()
    subs = re.findall(r"(?m)^### 2026-", texts[note90])
    ok = len(rows) == len(subs) == H.NJOURNAL
    print("    source '| 2026-' rows : %d" % len(rows))
    print("    note 90 '### 2026-'    : %d" % len(subs))
    if not ok:
        problems.append("record count mismatch: source %d, note90 %d, expected %d"
                        % (len(rows), len(subs), H.NJOURNAL))
    if state and state.get("journal_rows") not in (None, len(rows)):
        problems.append("state journal_rows=%s != source %d"
                        % (state.get("journal_rows"), len(rows)))

    # ---- 4. 4-column schema ----------------------------------------------
    print("\n[4] every record has 4 columns (pipes inside code spans / |x| masked)")
    four = 0
    for rec in rows:
        n = len(rec["cells"])
        if n == 4:
            four += 1
            continue
        c2 = rec["cells"][1].replace("**", "")[:44]
        key = (rec["cells"][0], c2)
        what = "3 columns" if n == 3 else "%d columns" % n
        if key in KNOWN_3COL:
            warnings.append("line %d (%s): %s -- historical, see docs/JOURNAL_RULES.md"
                            % (rec["line"], rec["cells"][0], what))
        else:
            problems.append("line %d (%s): %s -- new record, must be 4 columns"
                            % (rec["line"], rec["cells"][0], what))
    print("    4 columns: %d | other: %d (warnings), %d (errors)"
          % (four, len(warnings), len(problems and [p for p in problems if "columns" in p])))
    for w in warnings:
        print("      WARN  " + w)

    # ---- 5. numeric tokens -----------------------------------------------
    print("\n[5] numeric tokens (numbers with units/signs + hex)")
    src_tok = H.tokens(H.RAW)
    all_tok = H.tokens("".join(texts.values()))
    noarch_tokens = set()
    for p, t in texts.items():
        if os.path.basename(p) != ARCHIVE_NAME:
            noarch_tokens |= H.tokens(t)
    miss_all = sorted(src_tok - all_tok)
    miss_noarch = sorted(src_tok - noarch_tokens)
    print("    source tokens        : %d" % len(src_tok))
    print("    missing (all files)  : %d" % len(miss_all))
    print("    missing (no archive) : %d" % len(miss_noarch))
    if miss_all:
        problems.append("%d tokens missing in vault: %s" % (len(miss_all), ", ".join(miss_all[:10])))
    if miss_noarch:
        problems.append("%d tokens missing outside archive: %s"
                        % (len(miss_noarch), ", ".join(miss_noarch[:10])))
    print("    LOST: %d" % len(miss_noarch))

    # ---- 6. wikilinks -----------------------------------------------------
    print("\n[6] wikilinks")
    names = set()
    for p in files:
        base = os.path.splitext(os.path.basename(p))[0]
        names.add(base)
        names.add(os.path.splitext(os.path.relpath(p, H.VAULT).replace("\\", "/"))[0])
    aliases = {}
    for p, t in texts.items():
        m = re.search(r"(?s)^---\n(.*?)\n---", t)
        al = []
        if m:
            mm = re.search(r"(?ms)^aliases:\s*\n((?:\s+-\s+.*\n)+)", m.group(1) + "\n")
            if mm:
                for line in mm.group(1).split("\n"):
                    line = line.strip()
                    if line.startswith("- "):
                        al.append(line[2:].strip().strip('"'))
        aliases[p] = al
    alias_names = {a for al in aliases.values() for a in al}
    links = 0
    broken = []
    alias_only = []
    for p, t in texts.items():
        for m in re.finditer(r"\[\[([^\]|#]+)", t):
            links += 1
            tgt = m.group(1).strip().rstrip("\\")
            base = os.path.basename(tgt)
            if tgt in names or base in names:
                continue
            if tgt in alias_names or base in alias_names:
                alias_only.append((os.path.basename(p), tgt))
            else:
                broken.append((os.path.basename(p), tgt))
    print("    links: %d | broken: %d | alias-only: %d" % (links, len(broken), len(alias_only)))
    for b in broken[:10]:
        print("      BROKEN %s -> %s" % b)
    for b in alias_only[:10]:
        print("      ALIAS-ONLY %s -> %s (independent verifier calls this broken)" % b)
    if broken:
        problems.append("%d broken wikilinks" % len(broken))
    if alias_only:
        problems.append("%d wikilinks resolve only via alias" % len(alias_only))

    # ---- 7. encoding ------------------------------------------------------
    print("\n[7] encoding: UTF-8 without BOM, LF only")
    bad = []
    for p in files:
        raw = io.open(p, "rb").read()
        if raw.startswith(b"\xef\xbb\xbf"):
            bad.append((os.path.basename(p), "BOM"))
        if b"\r" in raw:
            bad.append((os.path.basename(p), "CR"))
    print("    files with BOM/CR: %d" % len(bad))
    for b in bad[:10]:
        print("      %s: %s" % b)
    if bad:
        problems.append("%d notes with BOM/CR" % len(bad))

    # ---- 8. long table cells ---------------------------------------------
    print("\n[8] table cells > 500 chars outside the archive")
    long_rows = 0
    for p, t in texts.items():
        if os.path.basename(p) == ARCHIVE_NAME:
            continue
        for line in t.split("\n"):
            if line.strip().startswith("|"):
                cells = line.strip().strip("|").split("|")
                if max(len(c) for c in cells) > 500:
                    long_rows += 1
                    print("      %s: %s" % (os.path.basename(p), line[:80]))
    print("    long rows outside archive: %d" % long_rows)
    if long_rows:
        problems.append("%d table rows with a cell > 500 chars" % long_rows)

    # ---- 9. frontmatter ---------------------------------------------------
    print("\n[9] frontmatter (tags/date) in every note except the archive")
    missing_fm = []
    for p, t in texts.items():
        if os.path.basename(p) == ARCHIVE_NAME:
            continue
        if not t.startswith("---\n"):
            missing_fm.append(os.path.basename(p))
            continue
        block = t.split("---\n")[1]
        if "tags:" not in block or "date:" not in block:
            missing_fm.append(os.path.basename(p) + " (no tags/date)")
    print("    notes without frontmatter: %d" % len(missing_fm))
    if missing_fm:
        problems.append("frontmatter missing: %s" % ", ".join(missing_fm))

    # ---- 10. verbatim coverage -------------------------------------------
    print("\n[10] verbatim coverage of source cells and lines (archive excluded)")
    missing_units = 0
    checked = 0
    for rec in rows:
        for c in rec["cells"]:
            checked += 1
            n = norm(c)
            if len(n) >= 3 and n not in noarch:
                missing_units += 1
                print("      CELL line %d not found: %s" % (rec["line"], n[:70]))
    rc = H.split_row(H.recheck_row())
    for c in rc:
        checked += 1
        n = norm(c)
        if len(n) >= 3 and n not in noarch:
            missing_units += 1
            print("      CELL (recheck) not found: %s" % n[:70])
    sep = re.compile(r"^[\s\-:|]+$")
    for i, ln in enumerate(H.RAW.split("\n")):
        if not ln.strip() or sep.match(ln):
            continue
        if re.match(r"^\|\s*2026-", ln) or ln.strip().startswith("| Перепроверка"):
            continue
        checked += 1
        if norm(ln.lstrip("#")) not in noarch:
            missing_units += 1
            print("      LINE %d not found: %s" % (i + 1, norm(ln)[:70]))
    print("    units checked: %d | not found: %d" % (checked, missing_units))
    if missing_units:
        problems.append("%d source units not present verbatim" % missing_units)

    # ---- summary ----------------------------------------------------------
    print("\n=== RESULT ===")
    if warnings:
        print("warnings: %d (not fatal)" % len(warnings))
    if problems:
        for p in problems:
            print("FAIL: " + p)
        print("AUDIT: FAILED (%d problems)" % len(problems))
        return 2
    print("tokens lost: 0 | broken links: 0 | records: %d | BOM/CRLF: 0" % len(rows))
    print("AUDIT: CLEAN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
