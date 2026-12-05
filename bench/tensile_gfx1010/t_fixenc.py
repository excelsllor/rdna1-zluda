import io, sys

p = r'D:\Ai_Progs\Zluda\bench\tensile_gfx1010\REPORT.md'
raw = open(p, 'rb').read()
txt = raw.decode('utf-8')
if txt.startswith('\ufeff'):
    txt = txt[1:]
print('before: em-dash count', txt.count('\u2014'), 'mojibake', txt.count('\u0432\u0402'))
fixed = txt.encode('cp1251', errors='strict').decode('utf-8', errors='strict')
print('after : em-dash count', fixed.count('\u2014'))
assert '\u0432\u0402' not in fixed
open(p, 'w', encoding='utf-8', newline='\n').write(fixed)
print('bytes now', len(fixed.encode('utf-8')))
print(fixed[:200])
