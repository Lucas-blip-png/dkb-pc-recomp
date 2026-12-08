"""Software E4M3 (8-bit float) conversions for cooperative matrices, written as SPIR-V assembly text.

AMD's frame generation 4.0.2 keeps weights and activations of its last layers as `OpTypeFloat 8 Float8E4M3EXT`
cooperative matrices. An RX 7900 XTX has no instruction for the conversions, so the rewrite keeps the bytes in 8-bit
unsigned integer matrices and converts with the element-wise arithmetic every cooperative matrix supports: integer
add, subtract, multiply, divide, float add, subtract, multiply, and the conversions. There is no select, compare,
shift or bitwise operation on a matrix, so each test is an integer division.

E4M3 (the "FN" form): 1 sign bit, 4 exponent bits (bias 7), 3 mantissa bits, no infinities.
  exponent 0:      value = mantissa * 2^-9
  exponent 1..15:  value = (8 + mantissa) * 2^(exponent - 10)
The largest magnitude is 448 (0x7E); 0x7F and 0xFF are NaN.

This file is the single place the arithmetic lives: `decode` and `encode` take an `Emit` object and return ids, and
`reference_decode` / `reference_encode` are the plain Python versions the tests compare the GPU against.
"""
import struct


class Emit:
    """Collects SPIR-V assembly lines. Types and constants are deduplicated by name; `prefix` keeps ids unique."""

    def __init__(self, prefix="s8_", scope="%uint_3", rows="%uint_16", cols="%uint_16", scalars=None):
        self.prefix, self.scope, self.rows, self.cols = prefix, scope, rows, cols
        self.decls, self.body, self.decor, self.n = [], [], [], 0
        self.known = {}
        # scalar type ids the module already has, by kind: "u8", "u32", "f32", "f16"
        self.scalars = dict(scalars or {})
        self.use_ids = {}

    def fresh(self, hint="t"):
        self.n += 1
        return "%%%s%s%d" % (self.prefix, hint, self.n)

    def scalar(self, kind):
        if kind not in self.scalars:
            name = "%%%s%s" % (self.prefix, kind)
            text = {"u8": "OpTypeInt 8 0", "u32": "OpTypeInt 32 0", "f32": "OpTypeFloat 32",
                    "f16": "OpTypeFloat 16"}[kind]
            self.decls.append("%s = %s" % (name, text))
            self.scalars[kind] = name
        return self.scalars[kind]

    def use_const(self, use):
        if use not in self.use_ids:
            name = "%%%suse%d" % (self.prefix, use)
            self.decls.append("%s = OpConstant %s %d" % (name, self.scalar("u32"), use))
            self.use_ids[use] = name
        return self.use_ids[use]

    def mat(self, kind, use):
        key = ("mat", kind, use)
        if key not in self.known:
            name = "%%%sm_%s_%d" % (self.prefix, kind, use)
            self.decls.append("%s = OpTypeCooperativeMatrixKHR %s %s %s %s %s"
                              % (name, self.scalar(kind), self.scope, self.rows, self.cols, self.use_const(use)))
            self.known[key] = name
        return self.known[key]

    def const(self, kind, use, value):
        """A matrix with every element equal to `value` (an int, or a float for the float kinds)."""
        key = ("c", kind, use, value)
        if key not in self.known:
            skey = ("s", kind, value)
            if skey not in self.known:
                sname = self.fresh("k")
                if kind in ("f32", "f16"):
                    # a hex float literal, so the constant is exact
                    self.decls.append("%s = OpConstant %s %s" % (sname, self.scalar(kind), float(value).hex()))
                else:
                    self.decls.append("%s = OpConstant %s %d" % (sname, self.scalar(kind), value))
                self.known[skey] = sname
            name = self.fresh("c")
            self.decls.append("%s = OpConstantComposite %s %s" % (name, self.mat(kind, use), self.known[skey]))
            self.known[key] = name
        return self.known[key]

    def op(self, opcode, kind, use, *args, exact=False):
        r = self.fresh()
        self.body.append("%s = %s %s %s" % (r, opcode, self.mat(kind, use), " ".join(args)))
        if exact:
            self.decor.append("OpDecorate %s NoContraction" % r)
        return r


def _bool(e, n, bound, use):
    """1 where n >= 1, else 0, for an unsigned 32-bit matrix n with elements at most `bound`."""
    k = e.const("u32", use, bound)
    below = e.op("OpUDiv", "u32", use, e.op("OpISub", "u32", use, k, n), k)
    return e.op("OpISub", "u32", use, e.const("u32", use, 1), below)


def _ge(e, a, k, use):
    """1 where a >= k, else 0, for an unsigned matrix a below 2^31 and a constant k >= 1."""
    return _bool(e, e.op("OpUDiv", "u32", use, a, e.const("u32", use, k)), 1 << 31, use)


def decode(e, bytes_u8, src_use, out_kind, out_use):
    """E4M3 bytes (a u8 matrix of use `src_use`) to a float matrix of `out_kind` ("f32" or "f16") and `out_use`."""
    u = src_use
    b = e.op("OpUConvert", "u32", u, bytes_u8)
    C = lambda v: e.const("u32", u, v)
    div = lambda a, k: e.op("OpUDiv", "u32", u, a, C(k))
    mul = lambda a, k: e.op("OpIMul", "u32", u, a, C(k))
    sub = lambda a, c: e.op("OpISub", "u32", u, a, c)
    add = lambda a, c: e.op("OpIAdd", "u32", u, a, c)
    imul = lambda a, c: e.op("OpIMul", "u32", u, a, c)
    s = div(b, 128)
    q = div(b, 8)
    ex = sub(q, mul(s, 16))
    m = sub(b, mul(q, 8))
    e3 = div(ex, 8)
    h4 = div(ex, 4)
    h2 = div(ex, 2)
    e2 = sub(h4, mul(e3, 2))
    e1 = sub(h2, mul(h4, 2))
    e0 = sub(ex, mul(h2, 2))
    one = C(1)
    z = imul(imul(sub(one, e0), sub(one, e1)), imul(sub(one, e2), sub(one, e3)))   # 1 where the exponent is 0
    mant = add(m, mul(sub(one, z), 8))
    pw = imul(imul(add(one, e0), add(one, mul(e1, 3))), imul(add(one, mul(e2, 15)), add(one, mul(e3, 255))))  # 2^ex
    mag = imul(imul(mant, pw), add(one, z))            # at most 15 * 32768 * 1: the value times 2^10
    f = e.op("OpConvertUToF", "f32", u, mag)
    f = e.op("OpFMul", "f32", u, f, e.const("f32", u, 2.0 ** -10), exact=True)
    sf = e.op("OpConvertUToF", "f32", u, s)
    sign = e.op("OpFSub", "f32", u, e.const("f32", u, 1.0), e.op("OpFAdd", "f32", u, sf, sf, exact=True), exact=True)
    f = e.op("OpFMul", "f32", u, f, sign, exact=True)
    if (out_kind, out_use) == ("f32", u):
        return f
    return e.op("OpFConvert", out_kind, out_use, f)


def encode(e, value_f32, src_use, out_use):
    """A 32-bit float matrix of use `src_use` to E4M3 bytes (a u8 matrix of `out_use`): round to nearest, ties to
    even; magnitudes of 448 and above (and NaN) become 448.

    All rounding is done on integers. A float trick (add and subtract a large constant, or Veltkamp's split) is not
    used: on RADV 26.3.1 the driver simplified it away even with NoContraction, and 24% of test values came out
    truncated instead of rounded (seen in a GPU test of an earlier version).
    """
    u = src_use
    C = lambda v: e.const("u32", u, v)
    iop = lambda o, a, c: e.op(o, "u32", u, a, c)
    div = lambda a, k: iop("OpUDiv", a, C(k))
    mulk = lambda a, k: iop("OpIMul", a, C(k))
    sub = lambda a, c: iop("OpISub", a, c)
    add = lambda a, c: iop("OpIAdd", a, c)
    mul = lambda a, c: iop("OpIMul", a, c)
    x = e.op("OpBitcast", "u32", u, value_f32)
    s = div(x, 1 << 31)
    mag = sub(x, mulk(s, 1 << 31))                      # the bits of |value|

    # 2^-6 and above: |value| = 1.F * 2^(E - 127). k = E * 8 + (top three bits of F); the byte is k - 960 after
    # rounding on the next bit (guard) and the rest (sticky). A carry out of the mantissa raises the exponent by
    # itself because k holds both.
    k = div(mag, 1 << 20)
    rem = sub(mag, mulk(k, 1 << 20))
    guard = div(rem, 1 << 19)
    sticky = _bool(e, sub(rem, mulk(guard, 1 << 19)), 1 << 19, u)
    odd = sub(k, mulk(div(k, 2), 2))
    k = add(k, mul(guard, _bool(e, add(sticky, odd), 2, u)))
    normal = _ge(e, mag, 0x3C800000, u)                 # |value| >= 2^-6
    byte_n = sub(mul(k, normal), mulk(normal, 960))

    # Below 2^-6: the byte is |value| * 2^9 rounded, 0 to 8 (8 is the byte of 2^-6 itself). y2 = |value| * 2^10 is
    # exact; its integer part gives the count and the guard bit, what is left of it is the sticky bit.
    small = sub(C(1), normal)
    a = e.op("OpBitcast", "f32", u, mul(mag, small))    # |value| where small, else 0, so the conversions stay in range
    y2 = e.op("OpFMul", "f32", u, a, e.const("f32", u, 1024.0))
    t = e.op("OpConvertFToU", "u32", u, y2)             # 0..15
    left = e.op("OpFSub", "f32", u, y2, e.op("OpConvertUToF", "f32", u, t))             # [0, 1), exact
    sticky_s = _bool(e, e.op("OpConvertFToU", "u32", u, e.op("OpFMul", "f32", u, left, e.const("f32", u, 2.0 ** 31))),
                     1 << 31, u)
    n = div(t, 2)
    guard_s = sub(t, mulk(n, 2))
    odd_s = sub(n, mulk(div(n, 2), 2))
    byte_s = add(n, mul(guard_s, _bool(e, add(sticky_s, odd_s), 2, u)))

    sat = _ge(e, mag, 0x43E00000, u)                    # |value| >= 448, infinities and NaN
    byte = add(mul(add(byte_n, byte_s), sub(C(1), sat)), mulk(sat, 0x7E))
    return e.op("OpUConvert", "u8", out_use, add(byte, mulk(s, 128)))


def reference_decode(b):
    s, ex, m = b >> 7, (b >> 3) & 15, b & 7
    v = m * 2.0 ** -9 if ex == 0 else (8 + m) * 2.0 ** (ex - 10)
    return -v if s else v


_TABLE = sorted((reference_decode(b), b) for b in range(0, 0x7F))   # the non-negative values, 0x7F (NaN) left out


def reference_encode(x):
    """Plain search: the nearest representable value, ties to the even byte; 448 and above, and NaN, give 448."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    s, mag = bits >> 31, bits & 0x7FFFFFFF
    a = struct.unpack("<f", struct.pack("<I", mag))[0]
    if mag >= 0x43E00000:
        return (s << 7) | 0x7E
    best = None
    for v, b in _TABLE:
        d = abs(v - a)
        if best is None or d < best[0] or (d == best[0] and b % 2 == 0):
            best = (d, b)
    return (s << 7) | best[1]
