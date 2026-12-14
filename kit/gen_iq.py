"""Emit Loom IR value helpers for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_M (ggml-common.h layouts).
@g_<fmt>_values(%w, %origin, %group) -> vector<32xf32>, the same contract as quant_values.loom's helpers.
Grid tables come from gguf-py (gguf.quants), which mirrors ggml's tables. Usage: gen_iq.py > iq_values.loom"""
import sys
import numpy as np
import gguf.quants as q


class F:
    def __init__(self, name, ret="vector<32xf32>"):
        self.n = 0
        self.out = [f"func.def inline @{name}(%w: buffer, %origin: offset, %group: index) -> ({ret}) {{",
                    "  %g = index.assume %group [range(%group, 0, 7)] : index"]

    def t(self, rhs):
        self.n += 1
        r = f"%t{self.n}"
        self.out.append(f"  {r} = {rhs}")
        return r

    def ic(self, v): return self.t(f"index.constant {v} : index")
    def c(self, v): return self.t(f"scalar.constant {v} : i32")
    def cf(self, v): return self.t(f"scalar.constant {float(v)!r} : f32")

    def pos(self, base, stride, extra=0):
        """byte offset origin + base + stride*g + extra"""
        p = self.ic(base + extra)
        if stride:
            p = self.t(f"index.add {p}, {self.t(f'index.mul %g, {self.ic(stride)} : index')} : index")
        return self.t(f"index.add %origin, {self.t(f'index.cast {p} : index to offset')} : offset")

    def bytes(self, base, stride, n, extra=0):
        o = self.pos(base, stride, extra)
        v = self.t(f"buffer.view %w[{o}] : buffer -> view<{n}xi8>")
        return self.t(f"vector.load {v}[0] : view<{n}xi8> -> vector<{n}xi8>")

    def u8(self, vec, n, i):
        b = self.t(f"vector.extract {vec}[{i}] : vector<{n}xi8> -> i8")
        return self.t(f"scalar.extui {b} : i8 to i32")

    def u32(self, vec4):
        w = self.t(f"vector.bitcast {vec4} : vector<4xi8> to vector<1xi32>")
        return self.t(f"vector.extract {w}[0] : vector<1xi32> -> i32")

    def u16(self, vec, n, i):
        lo, hi = self.u8(vec, n, i), self.u8(vec, n, i + 1)
        return self.ori(lo, self.shl(hi, 8))

    def andi(self, a, m): return self.t(f"scalar.andi {a}, {self.c(m) if isinstance(m, int) else m} : i32")
    def ori(self, a, b): return self.t(f"scalar.ori {a}, {b} : i32")
    def shr(self, a, s): return a if s == 0 else self.t(f"scalar.shrui {a}, {self.c(s) if isinstance(s, int) else s} : i32")
    def shl(self, a, s): return a if s == 0 else self.t(f"scalar.shli {a}, {self.c(s) if isinstance(s, int) else s} : i32")
    def tof(self, a): return self.t(f"scalar.sitofp {a} : i32 to f32")
    def mulf(self, a, b): return self.t(f"scalar.mulf {a}, {b} : f32")
    def addf(self, a, b): return self.t(f"scalar.addf {a}, {b} : f32")

    def d(self):
        v = self.t("buffer.view %w[%origin] : buffer -> view<1xf16>")
        h = self.t(f"view.load {v}[0] : view<1xf16> -> f16")
        return self.t(f"scalar.extf {h} : f16 to f32")

    def call(self, fn, *args, n=1):
        a = ", ".join(args)
        if n == 1:
            return self.t(f"func.call @{fn}({a}) : ({', '.join(['i32'] * len(args))}) -> (i32)")
        self.n += 1
        r0, r1 = f"%t{self.n}a", f"%t{self.n}b"
        self.out.append(f"  {r0}, {r1} = func.call @{fn}({a}) : (i32) -> (i32, i32)")
        return r0, r1

    def signed(self, mag, sword):
        sv = self.t(f"vector.splat {sword} : vector<32xi32>")
        z, one = self.c(0), self.c(1)
        iota = self.t(f"vector.iota {z} step {one} : vector<32xi32>")
        sh = self.t(f"vector.shrui {sv}, {iota} : vector<32xi32>")
        bits = self.t(f"vector.andi {sh}, {self.t('vector.splati 1 : vector<32xi32>')} : vector<32xi32>")
        bf = self.t(f"vector.uitofp {bits} : vector<32xi32> to vector<32xf32>")
        sign = self.t(f"vector.fmaf {bf}, {self.t('vector.splatf -2.0 : vector<32xf32>')}, "
                      f"{self.t('vector.splatf 1.0 : vector<32xf32>')} : vector<32xf32>")
        return self.t(f"vector.mulf {mag}, {sign} : vector<32xf32>")

    def isigned(self, words, sword):
        """ACT_Q8: magnitude bytes (8 words, every byte nonzero) with the sign bits of sword applied, per 32-bit word (SWAR):
        s = spread of the word's 4 sign bits to bit 0 of each byte ((nib * 0x204081) & 0x01010101, no carries), m = s * 255,
        word' = (mag ^ m) + s: a negative byte x becomes 256 - x (no carry out because x >= 1)."""
        out = []
        for k, w in enumerate(words):
            nib = self.andi(self.shr(sword, 4 * k), 15)
            s = self.andi(self.t(f"scalar.muli {nib}, {self.c(0x204081)} : i32"), 0x01010101)
            m = self.t(f"scalar.muli {s}, {self.c(255)} : i32")
            out.append(self.t(f"scalar.addi {self.t(f'scalar.xori {w}, {m} : i32')}, {s} : i32"))
        v = self.t(f"vector.from_elements {', '.join(out)} : vector<8xi32>")
        return self.t(f"vector.bitcast {v} : vector<8xi32> to vector<32xi8>")

    def idone(self, codes, scales):
        rt = ", ".join(["vector<32xi8>"] + ["f32"] * len(scales))
        self.out[0] = self.out[0].rsplit("->", 1)[0] + f"-> ({rt}) {{"
        self.out += [f"  func.return {codes}, {', '.join(scales)} : {rt}", "}", ""]
        return "\n".join(self.out)

    def words_to_f(self, words, signed=False):
        v = self.t(f"vector.from_elements {', '.join(words)} : vector<{len(words)}xi32>")
        b = self.t(f"vector.bitcast {v} : vector<{len(words)}xi32> to vector<32xi8>")
        return self.t(f"vector.{'sitofp' if signed else 'uitofp'} {b} : vector<32xi8> to vector<32xf32>")

    def cat(self, parts, width):
        """concat scalars-splatted parts (each width lanes) into vector<32xf32>"""
        vs = [self.t(f"vector.splat {p} : vector<{width}xf32>") for p in parts]
        while len(vs) > 1:
            w = width * 2
            vs = [self.t(f"vector.concat<0> {vs[i]}, {vs[i+1]} : vector<{width}xf32>, vector<{width}xf32> -> vector<{w}xf32>")
                  for i in range(0, len(vs), 2)]
            width = w
        return vs[0]

    def scale(self, vals, s):
        sv = s if s.startswith("%t") and "vector" in "" else s
        return self.t(f"vector.mulf {vals}, {sv} : vector<32xf32>")

    def done(self, r):
        self.out += [f"  func.return {r} : vector<32xf32>", "}", ""]
        return "\n".join(self.out)


def table(name, words, pairs):
    hexs = np.asarray(words, dtype="<u4").tobytes().hex()
    n = len(words)
    g = f"global.rodata.def @{name}_data = align(64) bytes(\"{hexs}\")\n"
    hi = n // 2 - 1 if pairs else n - 1
    body = [f"func.def inline @{name}(%index: i32) -> ({'i32, i32' if pairs else 'i32'}) {{",
            f"  %data = global.load @{name}_data : buffer",
            "  %zero = index.constant 0 : offset",
            f"  %view = buffer.view %data[%zero] : buffer -> view<{n}xi32>",
            f"  %bounded = scalar.assume %index [range(%index, 0, {hi})] : i32",
            "  %i = index.cast %bounded : i32 to index"]
    if pairs:
        body += ["  %two = index.constant 2 : index", "  %one = index.constant 1 : index",
                 "  %i0 = index.mul %i, %two : index", "  %i1 = index.add %i0, %one : index",
                 f"  %v0 = view.load %view[%i0] : view<{n}xi32> -> i32",
                 f"  %v1 = view.load %view[%i1] : view<{n}xi32> -> i32",
                 "  func.return %v0, %v1 : i32, i32"]
    else:
        body += [f"  %v = view.load %view[%i] : view<{n}xi32> -> i32", "  func.return %v : i32"]
    return g + "\n" + "\n".join(body) + "\n}\n"


def grid_words(cls, signed=False):
    cls.init_grid()
    g = cls.grid.reshape(-1).astype(np.int8 if signed else np.uint8)
    return np.frombuffer(g.tobytes(), dtype="<u4")


def ksigns():
    return np.array([i | ((bin(i).count("1") & 1) << 7) for i in range(128)], dtype=np.uint32)


def iq2_xxs():
    f = F("g_iq2_xxs_values")
    qs = f.bytes(2, 8, 8)
    aux1 = f.u32(f.bytes(6, 8, 4))
    words, sb = [], []
    for l in range(4):
        words += f.call("g_iq2xxs_grid", f.u8(qs, 8, l), n=2)
        sb.append(f.shl(f.call("g_ksigns_iq2xs", f.andi(f.shr(aux1, 7 * l), 127)), 8 * l))
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    v = f.t(f"vector.sitofp {f.isigned(words, sword)} : vector<32xi8> to vector<32xf32>")
    db = f.mulf(f.mulf(f.d(), f.addf(f.tof(f.shr(aux1, 28)), f.cf(0.5))), f.cf(0.25))
    return f.done(f.t(f"vector.mulf {v}, {f.t(f'vector.splat {db} : vector<32xf32>')} : vector<32xf32>"))


def iq2_xs():
    f = F("g_iq2_xs_values")
    qs = f.bytes(2, 8, 8)
    sc = f.u8(f.bytes(66, 1, 1), 1, 0)
    words, sb = [], []
    for l in range(4):
        qv = f.u16(qs, 8, 2 * l)
        words += f.call("g_iq2xs_grid", f.andi(qv, 511), n=2)
        sb.append(f.shl(f.call("g_ksigns_iq2xs", f.shr(qv, 9)), 8 * l))
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    v = f.t(f"vector.sitofp {f.isigned(words, sword)} : vector<32xi8> to vector<32xf32>")
    d = f.d()
    s0 = f.mulf(f.mulf(d, f.addf(f.tof(f.andi(sc, 15)), f.cf(0.5))), f.cf(0.25))
    s1 = f.mulf(f.mulf(d, f.addf(f.tof(f.shr(sc, 4)), f.cf(0.5))), f.cf(0.25))
    return f.done(f.t(f"vector.mulf {v}, {f.cat([s0, s1], 16)} : vector<32xf32>"))


def iq2_s():
    f = F("g_iq2_s_values")
    qs = f.bytes(2, 4, 4)
    sword = f.u32(f.bytes(34, 4, 4))
    qh = f.u8(f.bytes(66, 1, 1), 1, 0)
    sc = f.u8(f.bytes(74, 1, 1), 1, 0)
    words = []
    for l in range(4):
        idx = f.ori(f.u8(qs, 4, l), f.andi(f.shl(qh, 8 - 2 * l), 0x300))
        words += f.call("g_iq2s_grid", idx, n=2)
    v = f.t(f"vector.sitofp {f.isigned(words, sword)} : vector<32xi8> to vector<32xf32>")
    d = f.d()
    s0 = f.mulf(f.mulf(d, f.addf(f.tof(f.andi(sc, 15)), f.cf(0.5))), f.cf(0.25))
    s1 = f.mulf(f.mulf(d, f.addf(f.tof(f.shr(sc, 4)), f.cf(0.5))), f.cf(0.25))
    return f.done(f.t(f"vector.mulf {v}, {f.cat([s0, s1], 16)} : vector<32xf32>"))


def iq3_xxs():
    f = F("g_iq3_xxs_values")
    qs = f.bytes(2, 8, 8)
    aux = f.u32(f.bytes(66, 4, 4))
    words = [f.call("g_iq3xxs_grid", f.u8(qs, 8, k)) for k in range(8)]
    sb = [f.shl(f.call("g_ksigns_iq2xs", f.andi(f.shr(aux, 7 * l), 127)), 8 * l) for l in range(4)]
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    v = f.t(f"vector.sitofp {f.isigned(words, sword)} : vector<32xi8> to vector<32xf32>")
    db = f.mulf(f.mulf(f.d(), f.addf(f.tof(f.shr(aux, 28)), f.cf(0.5))), f.cf(0.5))
    return f.done(f.t(f"vector.mulf {v}, {f.t(f'vector.splat {db} : vector<32xf32>')} : vector<32xf32>"))


def iq1_m():
    f = F("g_iq1_m_values")
    qs = f.bytes(0, 4, 4)
    qh = f.bytes(32, 2, 2)
    scb = f.bytes(48, 0, 8)
    sc = [f.u16(scb, 8, 2 * k) for k in range(4)]
    bits = f.ori(f.ori(f.shr(sc[0], 12), f.andi(f.shr(sc[1], 8), 0xF0)),
                 f.ori(f.andi(f.shr(sc[2], 4), 0xF00), f.andi(sc[3], 0xF000)))
    b16 = f.t(f"scalar.trunci {bits} : i32 to i16")
    d = f.t(f"scalar.extf {f.t(f'scalar.bitcast {b16} : i16 to f16')} : f16 to f32")
    # this group's u16 of scales: sc[g/2], shift 6 (g%2)
    half = f.t(f"index.div %g, {f.ic(2)} : index")
    bv = f.t("buffer.view %w[%origin] : buffer -> view<28xi16>")
    sidx = f.t(f"index.add {half}, {f.ic(24)} : index")
    s16 = f.t(f"view.load {bv}[{sidx}] : view<28xi16> -> i16")
    s32 = f.t(f"scalar.extui {s16} : i16 to i32")
    odd = f.t(f"index.cast {f.t(f'index.rem %g, {f.ic(2)} : index')} : index to i32")
    sh = f.t(f"scalar.muli {odd}, {f.c(6)} : i32")
    sg = f.shr(s32, sh)
    dl = []
    for k in (0, 3):
        s = f.andi(f.shr(sg, k), 7)
        dl.append(f.mulf(d, f.tof(f.t(f"scalar.addi {f.shl(s, 1)}, {f.c(1)} : i32"))))
    words, deltas = [], []
    for l in range(4):
        nib = f.andi(f.shr(f.u8(qh, 2, l // 2), 4 * (l % 2)), 15)
        idx = f.ori(f.u8(qs, 4, l), f.shl(f.andi(nib, 7), 8))
        words += f.call("g_iq1s_grid", idx, n=2)
        neg = f.tof(f.shr(nib, 3))  # 1.0 when bit 3 set
        deltas.append(f.t(f"scalar.fmaf {neg}, {f.cf(-0.25)}, {f.cf(0.125)} : f32"))
    g = f.words_to_f(words, signed=True)
    dv = f.cat(deltas, 8)
    gd = f.t(f"vector.addf {g}, {dv} : vector<32xf32>")
    return f.done(f.t(f"vector.mulf {gd}, {f.cat(dl, 16)} : vector<32xf32>"))


# ---- ACT_Q8 integer codes: @g_<fmt>_icodes(%w, %origin, %group) -> (vector<32xi8>, scale[, scale of values 16..31]) ----
def iq2_xxs_ic():
    f = F("g_iq2_xxs_icodes")
    qs = f.bytes(2, 8, 8)
    aux1 = f.u32(f.bytes(6, 8, 4))
    words, sb = [], []
    for l in range(4):
        words += f.call("g_iq2xxs_grid", f.u8(qs, 8, l), n=2)
        sb.append(f.shl(f.call("g_ksigns_iq2xs", f.andi(f.shr(aux1, 7 * l), 127)), 8 * l))
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    codes = f.isigned(words, sword)
    db = f.mulf(f.mulf(f.d(), f.addf(f.tof(f.shr(aux1, 28)), f.cf(0.5))), f.cf(0.25))
    return f.idone(codes, [db])


def iq2_xs_ic():
    f = F("g_iq2_xs_icodes")
    qs = f.bytes(2, 8, 8)
    sc = f.u8(f.bytes(66, 1, 1), 1, 0)
    words, sb = [], []
    for l in range(4):
        qv = f.u16(qs, 8, 2 * l)
        words += f.call("g_iq2xs_grid", f.andi(qv, 511), n=2)
        sb.append(f.shl(f.call("g_ksigns_iq2xs", f.shr(qv, 9)), 8 * l))
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    codes = f.isigned(words, sword)
    d = f.d()
    s0 = f.mulf(f.mulf(d, f.addf(f.tof(f.andi(sc, 15)), f.cf(0.5))), f.cf(0.25))
    s1 = f.mulf(f.mulf(d, f.addf(f.tof(f.shr(sc, 4)), f.cf(0.5))), f.cf(0.25))
    return f.idone(codes, [s0, s1])


def iq2_s_ic():
    f = F("g_iq2_s_icodes")
    qs = f.bytes(2, 4, 4)
    sword = f.u32(f.bytes(34, 4, 4))
    qh = f.u8(f.bytes(66, 1, 1), 1, 0)
    sc = f.u8(f.bytes(74, 1, 1), 1, 0)
    words = []
    for l in range(4):
        idx = f.ori(f.u8(qs, 4, l), f.andi(f.shl(qh, 8 - 2 * l), 0x300))
        words += f.call("g_iq2s_grid", idx, n=2)
    codes = f.isigned(words, sword)
    d = f.d()
    s0 = f.mulf(f.mulf(d, f.addf(f.tof(f.andi(sc, 15)), f.cf(0.5))), f.cf(0.25))
    s1 = f.mulf(f.mulf(d, f.addf(f.tof(f.shr(sc, 4)), f.cf(0.5))), f.cf(0.25))
    return f.idone(codes, [s0, s1])


def iq3_xxs_ic():
    f = F("g_iq3_xxs_icodes")
    qs = f.bytes(2, 8, 8)
    aux = f.u32(f.bytes(66, 4, 4))
    words = [f.call("g_iq3xxs_grid", f.u8(qs, 8, k)) for k in range(8)]
    sb = [f.shl(f.call("g_ksigns_iq2xs", f.andi(f.shr(aux, 7 * l), 127)), 8 * l) for l in range(4)]
    sword = f.ori(f.ori(sb[0], sb[1]), f.ori(sb[2], sb[3]))
    codes = f.isigned(words, sword)
    db = f.mulf(f.mulf(f.d(), f.addf(f.tof(f.shr(aux, 28)), f.cf(0.5))), f.cf(0.5))
    return f.idone(codes, [db])


def iq3_s_ic():
    """block_iq3_s (110 B): d, qs[64] at 2, qh[8] at 66, signs[32] at 74, scales[4] at 106; grid/scale helpers of
    quant_values.loom (@g_iq3s_grid, @g_iq3_s_scale)."""
    f = F("g_iq3_s_icodes")
    qs = f.bytes(2, 8, 8)
    qh = f.u8(f.bytes(66, 1, 1), 1, 0)
    sword = f.u32(f.bytes(74, 4, 4))
    words = [f.call("g_iq3s_grid", f.ori(f.u8(qs, 8, k), f.shl(f.andi(f.shr(qh, k), 1), 8))) for k in range(8)]
    codes = f.isigned(words, sword)
    db = f.t("func.call @g_iq3_s_scale(%w, %origin, %g) : (buffer, offset, index) -> (f32)")
    return f.idone(codes, [db])


def iq3_s_v():
    """@g_iq3_s_values from the integer codes (replaces the kit's float-sign version)."""
    f = F("g_iq3_s_values")
    qs = f.bytes(2, 8, 8)
    qh = f.u8(f.bytes(66, 1, 1), 1, 0)
    sword = f.u32(f.bytes(74, 4, 4))
    words = [f.call("g_iq3s_grid", f.ori(f.u8(qs, 8, k), f.shl(f.andi(f.shr(qh, k), 1), 8))) for k in range(8)]
    v = f.t(f"vector.sitofp {f.isigned(words, sword)} : vector<32xi8> to vector<32xf32>")
    db = f.t("func.call @g_iq3_s_scale(%w, %origin, %g) : (buffer, offset, index) -> (f32)")
    return f.done(f.t(f"vector.mulf {v}, {f.t(f'vector.splat {db} : vector<32xf32>')} : vector<32xf32>"))


def iq1_m_ic():
    """codes 8 * grid + (bit 3 of the 8-value nibble ? -1 : +1), scales d (2 s + 1) / 8 per 16 values."""
    f = F("g_iq1_m_icodes")
    qs = f.bytes(0, 4, 4)
    qh = f.bytes(32, 2, 2)
    scb = f.bytes(48, 0, 8)
    sc = [f.u16(scb, 8, 2 * k) for k in range(4)]
    bits = f.ori(f.ori(f.shr(sc[0], 12), f.andi(f.shr(sc[1], 8), 0xF0)),
                 f.ori(f.andi(f.shr(sc[2], 4), 0xF00), f.andi(sc[3], 0xF000)))
    b16 = f.t(f"scalar.trunci {bits} : i32 to i16")
    d = f.t(f"scalar.extf {f.t(f'scalar.bitcast {b16} : i16 to f16')} : f16 to f32")
    half = f.t(f"index.div %g, {f.ic(2)} : index")
    bv = f.t("buffer.view %w[%origin] : buffer -> view<28xi16>")
    sidx = f.t(f"index.add {half}, {f.ic(24)} : index")
    s16 = f.t(f"view.load {bv}[{sidx}] : view<28xi16> -> i16")
    s32 = f.t(f"scalar.extui {s16} : i16 to i32")
    odd = f.t(f"index.cast {f.t(f'index.rem %g, {f.ic(2)} : index')} : index to i32")
    sh = f.t(f"scalar.muli {odd}, {f.c(6)} : i32")
    sg = f.shr(s32, sh)
    dl = []
    for k in (0, 3):
        s = f.andi(f.shr(sg, k), 7)
        dl.append(f.mulf(f.mulf(d, f.tof(f.t(f"scalar.addi {f.shl(s, 1)}, {f.c(1)} : i32"))), f.cf(0.125)))
    words, dw = [], []
    for l in range(4):
        nib = f.andi(f.shr(f.u8(qh, 2, l // 2), 4 * (l % 2)), 15)
        idx = f.ori(f.u8(qs, 4, l), f.shl(f.andi(nib, 7), 8))
        words += f.call("g_iq1s_grid", idx, n=2)
        neg = f.t(f"scalar.subi {f.c(0)}, {f.shr(nib, 3)} : i32")
        w = f.ori(f.andi(neg, -16843010), f.c(16843009))   # bit set: 0xFFFFFFFF (-1 per byte), else 0x01010101
        dw += [w, w]
    gv = f.t(f"vector.bitcast {f.t(f'vector.from_elements {chr(44).join(words)} : vector<8xi32>')} : vector<8xi32> to vector<32xi8>")
    g8 = f.t(f"vector.shli {gv}, {f.t('vector.splati 3 : vector<32xi8>')} : vector<32xi8>")
    dv = f.t(f"vector.bitcast {f.t(f'vector.from_elements {chr(44).join(dw)} : vector<8xi32>')} : vector<8xi32> to vector<32xi8>")
    codes = f.t(f"vector.addi {g8}, {dv} : vector<32xi8>")
    return f.idone(codes, dl)


def main():
    out = ["// IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ1_M value helpers (ISTA-DASLab GSQ-RCO quants mix them in).",
           "// Generated by kit/gen_iq.py from gguf-py's tables (= ggml iq2xxs/iq2xs/iq2s/iq3xxs/iq1s grids).",
           "// Layouts: ggml-common.h block_iq2_xxs (66 B), iq2_xs (74 B), iq2_s (82 B), iq3_xxs (98 B), iq1_m (56 B).", ""]
    out.append(table("g_ksigns_iq2xs", ksigns(), False))
    out.append(table("g_iq2xxs_grid", grid_words(q.IQ2_XXS), True))
    out.append(table("g_iq2xs_grid", grid_words(q.IQ2_XS), True))
    out.append(table("g_iq2s_grid", grid_words(q.IQ2_S), True))
    out.append(table("g_iq3xxs_grid", grid_words(q.IQ3_XXS), False))
    out.append(table("g_iq1s_grid", grid_words(q.IQ1_M, signed=True), True))
    for fn in (iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq1_m, iq2_xxs_ic, iq2_xs_ic, iq2_s_ic, iq3_xxs_ic, iq3_s_ic, iq1_m_ic, iq3_s_v):
        out.append(fn())
    sys.stdout.write("\n".join(out))


main()
