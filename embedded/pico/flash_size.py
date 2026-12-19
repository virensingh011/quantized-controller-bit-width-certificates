"""Flash footprint of each controller in a linked Pico image (as reported in Table III).
usage: python flash_size.py bench_flash_gcc.elf [nm-command]      (nm default: arm-none-eabi-nm)
size = controller code + library routines the controller calls (found by following bl/b targets and
linker veneers in the machine code) + its constant data (L*_W/B/M/S and LAY).
Excluded: harness/USB/printf code, 16-byte linker veneers, alignment padding.
Size-less asm routines (SDK __wrap_* functions) are measured up to the next non-literal-pool symbol."""
import re, struct, subprocess, sys, bisect
elf = sys.argv[1]; NM = sys.argv[2] if len(sys.argv) > 2 else "arm-none-eabi-nm"
data = open(elf, "rb").read()
shoff = struct.unpack_from("<I", data, 0x20)[0]; shentsize, shnum, _ = struct.unpack_from("<HHH", data, 0x2e)
secs = []
for i in range(shnum):
    n, t, f, a, o, s = struct.unpack_from("<IIIIII", data, shoff + i * shentsize); secs.append((t, a, o, s))
def read(addr, n):
    for t, a, o, s in secs:
        if t == 1 and a <= addr and addr + n <= a + s: return data[o + addr - a:o + addr - a + n]
syms = []
for l in subprocess.run([NM, "-S", "-n", elf], capture_output=True, text=True, check=True).stdout.splitlines():
    p = l.split()
    if len(p) == 4: syms.append((int(p[0], 16), int(p[1], 16), p[2], p[3]))
    elif len(p) == 3: syms.append((int(p[0], 16), 0, p[1], p[2]))
by = {}
for s in syms: by.setdefault(s[3], s)
funcs = sorted((s[0] & ~1, s[1], s[3]) for s in syms if s[2] in "Tt" and s[1] > 0)
starts = [f[0] for f in funcs]
size = {f[2]: f[1] for f in funcs}
def which(a):
    i = bisect.bisect_right(starts, a) - 1
    if i >= 0 and funcs[i][0] <= a < funcs[i][0] + funcs[i][1]: return funcs[i][2]
    return None
def asm_size(name):
    a = by[name][0] & ~1
    return min(s[0] for s in syms if s[0] > a + 1 and s[3] != "$d") - a
def targets(fn):
    a0, sz = by[fn][0] & ~1, size[fn]; b = read(a0, sz); out = set(); i = 0
    if fn.endswith("_veneer"):
        w = struct.unpack_from("<I", b, sz - 4)[0] & ~1; t = which(w)
        if not t:                                             # veneer to a size-less SDK asm routine
            m = [s[3] for s in syms if (s[0] & ~1) == w and s[3].startswith("__wrap_")]
            t = m[0] if m else None
        return {t} if t else set()
    while i + 2 <= sz:
        hw = struct.unpack_from("<H", b, i)[0]
        if (hw & 0xF800) == 0xF000 and i + 4 <= sz:
            h2 = struct.unpack_from("<H", b, i + 2)[0]
            if (h2 & 0xD000) == 0xD000:
                S = (hw >> 10) & 1; J1 = (h2 >> 13) & 1; J2 = (h2 >> 11) & 1
                off = (S << 24) | ((1 - (J1 ^ S)) << 23) | ((1 - (J2 ^ S)) << 22) | ((hw & 0x3FF) << 12) | ((h2 & 0x7FF) << 1)
                if S: off -= 1 << 25
                t = a0 + i + 4 + off; n = which(t)
                if n and n != fn: out.add(n)
                elif not n:                                   # size-less SDK asm routine
                    nm_ = [s[3] for s in syms if (s[0] & ~1) == (t & ~1) and s[3].startswith("__wrap_")]
                    if nm_: out.add(nm_[0])
            i += 4; continue
        if (hw & 0xF800) == 0xE000:
            off = (hw & 0x7FF) << 1
            if off & 0x800: off -= 0x1000
            n = which(a0 + i + 4 + off)
            if n and n != fn: out.add(n)
        i += 2
    return out
def closure(fn):
    seen = set(); st = [fn]
    while st:
        f = st.pop()
        if f not in size: continue                            # asm wrapper: sized separately, no further calls followed
        for c in targets(f):
            if c not in seen: seen.add(c); st.append(c)
    return seen
cfgs = sorted(n[len("ctrl_infer_"):] for n in by if n.startswith("ctrl_infer_"))
ro = sorted(s for s in syms if s[2] in "rR" and s[1] > 0 and re.fullmatch(r"L[0-3]_[WBMS]|LAY", s[3]))
blocks = []
for s in ro:
    if s[3] == "L0_B": blocks.append([])
    blocks[-1].append(s)
print(f"{'controller':14s} {'code':>5s} {'lib':>6s} {'data':>6s} {'total':>6s}")
tot = {}
for n, b in zip(cfgs, blocks):                                # blocks follow link order = ctrl_infer address order
    pass
order = sorted(cfgs, key=lambda n: by["ctrl_infer_" + n][0])
for n, b in zip(order, blocks):
    cl = closure("ctrl_infer_" + n)
    lib = sum(size[c] if c in size else asm_size(c) for c in cl if not c.endswith("_veneer"))
    d = sum(s[1] for s in b); code = size["ctrl_infer_" + n]
    tot[n] = code + lib + d
    print(f"{n:14s} {code:5d} {lib:6d} {d:6d} {tot[n]:6d}")
