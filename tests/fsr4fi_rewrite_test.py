"""The three shader rewrites of tools/fsr4fi (fp8rewrite, i64tex_rewrite, halfimage_rewrite) on small modules written
here, and the 8-bit float reference of fp8soft against the format's definition.

AMD's frame generation shaders use three things a driver may not take: 8-bit float matrices, a sampled image declared
with a 64-bit integer type, and images declared with a 16-bit float type. Each rewrite handles the shapes those
shaders use and must stop, naming the instruction, on any other use: a shape passed through unchanged would compile
and compute something else. Checked for each: the constructs are gone, a second run finds nothing to do, a module
without the construct is left alone, and an unknown use is an error. With spirv-as and spirv-val on PATH the results
are also assembled and validated; without them that part is skipped and said so.

The conversions themselves (fp8soft.decode and fp8soft.encode) are checked by running the instructions they emit, one
by one as SPIR-V defines them (run_emitted), over every byte and over floats chosen at the edges of rounding, against
the plain Python references. That runs the real emitted code, not a copy of its formula. What it cannot check is the
driver: that RADV computes each instruction as defined (the GPU lab test and the recordings check that).

Usage: python tests/fsr4fi_rewrite_test.py
"""
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'fsr4fi'))
import fp8rewrite          # noqa: E402
import fp8soft             # noqa: E402
import halfimage_rewrite   # noqa: E402
import i64tex_rewrite      # noqa: E402

HEAD = '''               OpCapability Shader
%s               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %%main "main"%s
               OpExecutionMode %%main LocalSize 1 1 1
%s       %%void = OpTypeVoid
         %%fn = OpTypeFunction %%void
'''

FP8 = HEAD % ('''               OpCapability Float16
               OpCapability Float8EXT
               OpCapability Float8CooperativeMatrixEXT
               OpCapability CooperativeMatrixKHR
               OpExtension "SPV_KHR_cooperative_matrix"
               OpExtension "SPV_EXT_float8"
''', '', '') + '''       %half = OpTypeFloat 16
      %float = OpTypeFloat 32
         %f8 = OpTypeFloat 8 Float8E4M3EXT
       %uint = OpTypeInt 32 0
     %uint_3 = OpConstant %uint 3
     %uint_8 = OpConstant %uint 8
     %uint_0 = OpConstant %uint 0
     %uint_1 = OpConstant %uint 1
     %uint_2 = OpConstant %uint 2
        %m8a = OpTypeCooperativeMatrixKHR %f8 %uint_3 %uint_8 %uint_8 %uint_0
        %m8b = OpTypeCooperativeMatrixKHR %f8 %uint_3 %uint_8 %uint_8 %uint_1
       %m32a = OpTypeCooperativeMatrixKHR %float %uint_3 %uint_8 %uint_8 %uint_0
       %m16a = OpTypeCooperativeMatrixKHR %half %uint_3 %uint_8 %uint_8 %uint_0
       %m16c = OpTypeCooperativeMatrixKHR %half %uint_3 %uint_8 %uint_8 %uint_2
     %null32 = OpConstantNull %m32a
    %null16a = OpConstantNull %m16a
     %null16 = OpConstantNull %m16c
     %null8b = OpConstantNull %m8b
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %a = OpFConvert %m8a %null32
          %b = OpFConvert %m32a %a
          %r = OpCooperativeMatrixMulAddKHR %m16c %a %null8b %null16
EXTRA               OpReturn
               OpFunctionEnd
'''

I64 = HEAD % ('''               OpCapability Int64
               OpCapability Int64ImageEXT
               OpExtension "SPV_EXT_shader_image_int64"
''', ' %tex', '''               OpDecorate %tex DescriptorSet 0
               OpDecorate %tex Binding 0
''') + '''       %uint = OpTypeInt 32 0
        %int = OpTypeInt 32 1
      %ulong = OpTypeInt 64 0
    %v4ulong = OpTypeVector %ulong 4
      %v2int = OpTypeVector %int 2
      %int_0 = OpConstant %int 0
      %coord = OpConstantComposite %v2int %int_0 %int_0
       %texT = OpTypeImage %ulong 2D 2 0 0 1 Unknown
        %ptr = OpTypePointer UniformConstant %texT
        %tex = OpVariable %ptr UniformConstant
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %t = OpLoad %texT %tex
          %f = OpImageFetch %v4ulong %t %coord Lod %int_0
          %x = OpCompositeExtract %ulong %f 0
EXTRA               OpReturn
               OpFunctionEnd
'''

HALF = HEAD % ('''               OpCapability Float16
               OpCapability StorageImageExtendedFormats
''', ' %tex %img', '''               OpDecorate %tex DescriptorSet 0
               OpDecorate %tex Binding 0
               OpDecorate %img DescriptorSet 0
               OpDecorate %img Binding 1
''') + '''       %half = OpTypeFloat 16
     %v4half = OpTypeVector %half 4
        %int = OpTypeInt 32 1
      %v2int = OpTypeVector %int 2
      %int_0 = OpConstant %int 0
      %coord = OpConstantComposite %v2int %int_0 %int_0
       %texT = OpTypeImage %half 2D 2 0 0 1 Unknown
       %imgT = OpTypeImage %half 2D 2 0 0 2 Rgba16f
       %ptrT = OpTypePointer UniformConstant %texT
       %ptrI = OpTypePointer UniformConstant %imgT
        %tex = OpVariable %ptrT UniformConstant
        %img = OpVariable %ptrI UniformConstant
EXTRATYPES       %main = OpFunction %void None %fn
      %entry = OpLabel
          %t = OpLoad %texT %tex
          %v = OpImageFetch %v4half %t %coord Lod %int_0
          %i = OpLoad %imgT %img
               OpImageWrite %i %coord WRITTEN
               OpReturn
               OpFunctionEnd
'''

TOOLS = all(shutil.which(t) for t in ('spirv-as', 'spirv-val', 'spirv-dis'))


def assemble(text, validate):
    """The module's bytes; raises when spirv-as (or, if asked, spirv-val) rejects it."""
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / 'm.spvasm', Path(t) / 'm.spv'
        src.write_text(text)
        subprocess.run(['spirv-as', '--target-env', 'vulkan1.3', '-o', str(dst), str(src)], check=True,
                       capture_output=True)
        if validate:
            subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(dst)], check=True, capture_output=True)
        return dst.read_bytes()


def e4m3(b):
    """The value of an E4M3 byte from the format's definition: sign, 4 exponent bits with bias 7, 3 mantissa bits."""
    s, ex, m = b >> 7, (b >> 3) & 15, b & 7
    v = (m / 8.0) * 2.0 ** -6 if ex == 0 else (1.0 + m / 8.0) * 2.0 ** (ex - 7)
    return -v if s else v


PACK = {32: (struct.Struct('<I'), struct.Struct('<f')), 16: (struct.Struct('<H'), struct.Struct('<e'))}


def fvalue(bits, w):
    """The value of a float of width w (32 or 16) given by its bits."""
    ints, floats = PACK[w]
    return floats.unpack(ints.pack(bits))[0]


def fbits(x, w):
    """The bits of x rounded to the nearest float of width w, ties to even (struct rounds so); too large for the width
    gives the infinity of its sign, as IEEE 754 rounding does."""
    ints, floats = PACK[w]
    try:
        return ints.unpack(floats.pack(x))[0]
    except OverflowError:
        return ints.unpack(floats.pack(math.copysign(math.inf, x)))[0]


class EvalError(Exception):
    pass


def run_emitted(e, inputs, flush32=False):
    """Runs the declarations and instructions an fp8soft.Emit collected, element by element, as SPIR-V defines each one.

    inputs: matrix id -> (matrix type id from e.mat, list of element values); integers as numbers, floats as their bit
    patterns, so signed zeros and NaN signs are kept. Returns every id's (type, values). Every element-wise operation
    of a cooperative matrix acts on each element alone, so a list of elements stands for any number of matrices.

    Floats of 32 and 16 bits are computed in Python's double and rounded once to their width: for one add, subtract
    or multiply of two such floats that gives the correctly rounded result (a double has more than twice their
    precision plus two bits). flush32 flushes 32-bit denormal inputs and results of the float arithmetic to zero, the
    other mode a driver may run in, so a result that depends on the mode shows up. An instruction this function does
    not know, an operand of the wrong type, an integer division by zero and a float-to-integer conversion out of range
    (undefined in SPIR-V) raise EvalError.
    """
    scalar, mat, consts = {}, {}, {}
    env = dict(inputs)
    n = len(next(iter(inputs.values()))[1])
    split = lambda line: re.match(r'(%[\w.]+) = (Op\w+)\s*(.*)$', line).groups()
    for line in e.decls:
        r, op, rest = split(line)
        a = rest.split()
        if op == 'OpTypeInt' and a[1] == '0':
            scalar[r] = ('u', int(a[0]))
        elif op == 'OpTypeFloat' and len(a) == 1:
            scalar[r] = ('f', int(a[0]))
        elif op == 'OpTypeCooperativeMatrixKHR':
            mat[r] = scalar[a[0]]
        elif op == 'OpConstant' and scalar[a[0]][0] == 'u':
            consts[r] = int(a[1], 0)
        elif op == 'OpConstant':
            v = float.fromhex(a[1])
            consts[r] = fbits(v, scalar[a[0]][1])
            if fvalue(consts[r], scalar[a[0]][1]) != v:
                raise EvalError('a float constant that is not exact in its width: ' + line)
        elif op == 'OpConstantComposite' and len(a) == 2:
            env[r] = (a[0], [consts[a[1]]] * n)
        else:
            raise EvalError('a declaration the evaluator does not know: ' + line)
    for line in e.decor:
        if not re.match(r'OpDecorate %[\w.]+ NoContraction$', line):
            raise EvalError('a decoration the evaluator does not know: ' + line)

    def flush(bits, w):
        return bits & 0x80000000 if flush32 and w == 32 and bits & 0x7F800000 == 0 else bits

    for line in e.body:
        r, op, rest = split(line)
        t, *args = rest.split()
        if t not in mat or not all(x in env for x in args):
            raise EvalError('an unknown type or operand: ' + line)
        cls, w = mat[t]
        ops = [env[x] for x in args]
        kinds = [mat[o[0]] for o in ops]
        mask = (1 << w) - 1
        if op in ('OpIAdd', 'OpISub', 'OpIMul', 'OpUDiv', 'OpFAdd', 'OpFSub', 'OpFMul'):
            if len(ops) != 2 or any(o[0] != t for o in ops) or cls != ('f' if op[2] == 'F' else 'u'):
                raise EvalError('operands not of the result type: ' + line)
            x, y = ops[0][1], ops[1][1]
            if op == 'OpIAdd':
                v = [(a + b) & mask for a, b in zip(x, y)]
            elif op == 'OpISub':
                v = [(a - b) & mask for a, b in zip(x, y)]
            elif op == 'OpIMul':
                v = [(a * b) & mask for a, b in zip(x, y)]
            elif op == 'OpUDiv':
                if 0 in y:
                    raise EvalError('a division by zero: ' + line)
                v = [a // b for a, b in zip(x, y)]
            else:
                f = {'OpFAdd': lambda a, b: a + b, 'OpFSub': lambda a, b: a - b, 'OpFMul': lambda a, b: a * b}[op]
                v = [flush(fbits(f(fvalue(flush(a, w), w), fvalue(flush(b, w), w)), w), w) for a, b in zip(x, y)]
        elif len(ops) != 1:
            raise EvalError('an instruction the evaluator does not know: ' + line)
        elif op == 'OpUConvert' and cls == 'u' and kinds[0][0] == 'u':
            v = [a & mask for a in ops[0][1]]
        elif op == 'OpConvertUToF' and cls == 'f' and kinds[0][0] == 'u':
            v = [fbits(float(a), w) for a in ops[0][1]]
        elif op == 'OpConvertFToU' and cls == 'u' and kinds[0][0] == 'f':
            v = []
            for a in ops[0][1]:
                x = fvalue(flush(a, kinds[0][1]), kinds[0][1])
                if not -1.0 < x < 2.0 ** w:      # NaN fails this too
                    raise EvalError('a conversion of %r out of range: %s' % (x, line))
                v.append(int(x))
        elif op == 'OpFConvert' and cls == 'f' and kinds[0][0] == 'f':
            v = [flush(fbits(fvalue(flush(a, kinds[0][1]), kinds[0][1]), w), w) for a in ops[0][1]]
        elif op == 'OpBitcast' and kinds[0][1] == w:
            v = list(ops[0][1])
        else:
            raise EvalError('an instruction the evaluator does not know: ' + line)
        env[r] = (t, v)
    return env


def main():
    bad = 0

    def check(name, ok, detail=''):
        nonlocal bad
        if not ok:
            bad += 1
            print('FAIL: %s %s' % (name, detail))

    def stops(name, fn, text, word):
        try:
            fn(text)
        except Exception as x:   # each module has its own RewriteError
            check(name, type(x).__name__ == 'RewriteError' and word in str(x), '(stopped with: %s)' % x)
        else:
            check(name, False, '(rewritten, expected an error)')

    # ---- 8-bit float matrices
    new, sites = fp8rewrite.rewrite_text(FP8.replace('EXTRA', ''))
    check('fp8 sites', sites == {'encode': 1, 'decode': 1, 'muladd': 1}, str(sites))
    check('fp8 gone', 'OpTypeFloat 8' not in new and 'Float8' not in new and 'SPV_EXT_float8' not in new)
    check('fp8 bytes kept as u8', '%f8 = OpTypeInt 8 0' in new and 'OpCapability Int8' in new)
    check('fp8 muladd operands decoded', '%r = OpCooperativeMatrixMulAddKHR %m16c %a %null8b' not in new
          and '%r = OpCooperativeMatrixMulAddKHR %m16c ' in new)
    check('fp8 second run', fp8rewrite.rewrite_text(new) is None)
    check('fp8 none', fp8rewrite.rewrite_text(I64.replace('EXTRA', '')) is None)
    stops('fp8 unknown use', fp8rewrite.rewrite_text, FP8.replace('EXTRA', '          %n = OpFNegate %m8a %a\n'),
          'OpFNegate')
    stops('fp8 encode from 16-bit', fp8rewrite.rewrite_text,
          FP8.replace('EXTRA', '          %n = OpFConvert %m8a %null16a\n'), 'not 32-bit float')
    stops('fp8 accumulator', fp8rewrite.rewrite_text,
          FP8.replace('EXTRA', '          %n = OpCooperativeMatrixMulAddKHR %m8a %null16a %null16a %a\n'),
          'accumulator')
    if TOOLS:
        try:
            assemble(new, False)
        except subprocess.CalledProcessError as x:
            check('fp8 assembles', False, x.stderr.decode()[:300])

    # ---- a sampled image declared with a 64-bit integer type
    new, n = i64tex_rewrite.rewrite_text(I64.replace('EXTRA', ''))
    check('i64 fetches', n == 1, str(n))
    check('i64 image is 32-bit', '%texT = OpTypeImage %uint 2D' in new and 'OpTypeImage %ulong' not in new)
    check('i64 value rebuilt', '%x = OpBitwiseOr %ulong %x_sh %x_lo64' in new
          and '%x_hi = OpCompositeExtract %uint %f_u 1' in new)
    check('i64 second run', i64tex_rewrite.rewrite_text(new) is None)
    check('i64 none', i64tex_rewrite.rewrite_text(HALF.replace('EXTRATYPES', '').replace('WRITTEN', '%v')) is None)
    check('i64 storage image left alone', i64tex_rewrite.rewrite_text(
        I64.replace('2D 2 0 0 1 Unknown', '2D 2 0 0 2 R64ui').replace('EXTRA', '')) is None)
    stops('i64 other component', i64tex_rewrite.rewrite_text,
          I64.replace('EXTRA', '          %y = OpCompositeExtract %ulong %f 1\n'), 'component other than 0')
    stops('i64 unknown use', i64tex_rewrite.rewrite_text,
          I64.replace('EXTRA', '          %q = OpImageQueryLevels %int %t\n'), 'OpImageQueryLevels')
    stops('i64 fetch used whole', i64tex_rewrite.rewrite_text,
          I64.replace('EXTRA', '          %q = OpCopyObject %v4ulong %f\n'), 'OpCopyObject')
    if TOOLS:
        try:
            assemble(new, True)
        except subprocess.CalledProcessError as x:
            check('i64 assembles and validates', False, (x.stderr + x.stdout).decode()[:300])

    # ---- images declared with a 16-bit float type (this rewrite works on the module's words)
    if TOOLS:
        half = HALF.replace('EXTRATYPES', '').replace('WRITTEN', '%v')
        data = assemble(half, False)
        try:
            assemble(half, True)
            check('half: the module is invalid before', False)
        except subprocess.CalledProcessError:
            pass
        out, counts = halfimage_rewrite.rewrite_bytes(data)
        check('half counts', counts == {'images': 2, 'writes': 1, 'reads': 1}, str(counts))
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / 'o.spv'
            f.write_bytes(out)
            r = subprocess.run(['spirv-val', '--target-env', 'vulkan1.3', str(f)], capture_output=True)
            check('half validates after', r.returncode == 0, (r.stderr + r.stdout).decode()[:300])
        check('half second run', halfimage_rewrite.rewrite_bytes(out) is None)
        check('half none', halfimage_rewrite.rewrite_bytes(assemble(I64.replace('EXTRA', ''), False)) is None)
        floats = ('      %float = OpTypeFloat 32\n    %v4float = OpTypeVector %float 4\n'
                  '      %zero = OpConstantNull %v4float\n')
        wrong = assemble(HALF.replace('EXTRATYPES', floats).replace('WRITTEN', '%zero'), False)
        stops('half: a write of another type', halfimage_rewrite.rewrite_bytes, wrong, 'type is not known')
    else:
        print('fsr4fi rewrite: spirv-as, spirv-val or spirv-dis is not on PATH; the assembled checks and the whole '
              'half-image rewrite were SKIPPED')
    stops('half: not a module', halfimage_rewrite.rewrite_bytes, bytes(20), 'not a SPIR-V module')
    stops('half: truncated', halfimage_rewrite.rewrite_bytes,
          struct.pack('<7I', 0x07230203, 0x00010600, 0, 9, 0, (5 << 16) | 22, 1), 'truncated')

    # ---- the 8-bit float reference against the format's definition
    check('decode table', all(fp8soft.reference_decode(b) == e4m3(b) for b in range(256) if b & 0x7F != 0x7F))
    finite = sorted((e4m3(b), b) for b in range(0x7F))
    check('encode of every value', all(fp8soft.reference_encode(s * v) == (b | (0x80 if s < 0 else 0))
                                       for v, b in finite for s in (1.0, -1.0) if v or s > 0))
    check('encode of -0', fp8soft.reference_encode(-0.0) == 0x80)
    check('encode of infinity and NaN', [fp8soft.reference_encode(x) for x in (float('inf'), float('-inf'), float('nan'))]
          [:2] == [0x7E, 0xFE] and fp8soft.reference_encode(float('nan')) & 0x7F == 0x7E)
    f32 = lambda x: struct.unpack('<f', struct.pack('<f', x))[0]
    ties = 0
    for (v0, b0), (v1, b1) in zip(finite, finite[1:]):
        mid = (v0 + v1) / 2.0
        if f32(mid) != mid:
            continue
        ties += 1
        even = b0 if b0 % 2 == 0 else b1
        bits = struct.unpack('<I', struct.pack('<f', mid))[0]
        up, down = (struct.unpack('<f', struct.pack('<I', bits + d))[0] for d in (1, -1))   # the floats next to it
        got = (fp8soft.reference_encode(mid), fp8soft.reference_encode(up), fp8soft.reference_encode(down))
        if got != (even, b1, b0):
            check('tie at %g' % mid, False)
    check('ties seen', ties == 126, str(ties))
    rng = random.Random(8)
    worst = 0
    for _ in range(100000):
        x = f32(rng.choice((1.0, -1.0)) * 2.0 ** rng.uniform(-12.0, 8.8))
        got = fp8soft.reference_encode(x)
        d = abs(e4m3(got & 0x7F) - abs(x))
        if abs(x) < 448.0:
            worst += (got >> 7) != (x < 0) or any(abs(v - abs(x)) < d for v, _ in finite)
        else:
            worst += got != (0x7E | (0x80 if x < 0 else 0))
    check('random values nearest, 448 and above clamped', worst == 0, '%d wrong' % worst)

    # ---- the emitted conversions, run instruction by instruction, against the references
    def emitted(name, fn, kind, use, values, expect, flush32):
        """Runs fn (which emits into a fresh Emit and returns the result id) on `values` in a matrix of `kind` and
        `use`; reports the inputs whose result bits differ from `expect`."""
        e = fp8soft.Emit()
        try:
            res = fn(e, '%in')
            env = run_emitted(e, {'%in': (e.mat(kind, use), values)}, flush32)
        except EvalError as x:
            check(name, False, '(%s)' % x)
            return None
        t, got = env[res]
        wrong = ['%#x: %#x not %#x' % (a, g, w) for a, g, w in zip(values, got, expect) if g != w]
        check(name, not wrong, '%d wrong, first %s' % (len(wrong), wrong[:4]))
        return t, e

    check('decode of 0x7F and 0xFF is +-480, of 0x80 -0.0', [fp8soft.reference_decode(b) for b in (0x7F, 0xFF)]
          == [480.0, -480.0] and math.copysign(1.0, fp8soft.reference_decode(0x80)) == -1.0)
    for src in (0, 1, 2):
        for out_kind, w in (('f32', 32), ('f16', 16)):
            for out in (0, 1, 2):
                expect = [fbits(fp8soft.reference_decode(b), w) for b in range(256)]
                for flush32 in (False, True):
                    name = 'decode use %d to %s use %d%s' % (src, out_kind, out, ' flushing' if flush32 else '')
                    r = emitted(name, lambda e, x: fp8soft.decode(e, x, src, out_kind, out), 'u8', src,
                                list(range(256)), expect, flush32)
                    if r:
                        check(name + ': result type', r[0] == r[1].mat(out_kind, out))

    # encode: every E4M3 value, the midpoints between neighbours (ties), the floats next to both, 448 and above,
    # infinities, NaN, zeros, 2^-10 (half the smallest step, a tie that goes to 0) and below, 32-bit denormals
    f32bits = lambda x: fbits(x, 32)
    edges = set()
    for v, _ in finite:
        edges.add(f32bits(v))
    for (v0, _), (v1, _) in zip(finite, finite[1:]):
        edges.add(f32bits((v0 + v1) / 2.0))
    edges |= {b + d for b in list(edges) for d in (-1, 1) if b + d >= 0}
    edges |= {f32bits(x) for x in (448.0, 464.0, 480.0, 512.0, 1e30, 3.4028234663852886e38, math.inf)}
    edges |= {0x43E00000 + d for d in (-1, 1, 2)}
    edges |= {0x7F800001, 0x7FC00000, 0x7FFFFFFF, 0x7FA00000}                           # NaN, quiet and signalling
    edges |= {f32bits(2.0 ** k) + d for k in range(-149, -9) for d in (-1, 0, 1)}       # 2^-10 and below
    edges |= {1, 2, 0x007FFFFF, 0x00400000, 0x00800000}                                 # 32-bit denormals
    edges = sorted(edges | {b | 0x80000000 for b in edges})
    expect = [fp8soft.reference_encode(fvalue(b, 32)) for b in edges]
    check('encode edges cover the ties', sum(1 for v0, v1 in zip(finite, finite[1:])
                                             if f32bits((v0[0] + v1[0]) / 2.0) in edges) == 126)
    for use in (0, 1, 2):
        for flush32 in (False, True):
            r = emitted('encode edges use %d%s' % (use, ' flushing' if flush32 else ''),
                        lambda e, x: fp8soft.encode(e, x, use, use), 'f32', use, edges, expect, flush32)
            if r:
                check('encode use %d: result type' % use, r[0] == r[1].mat('u8', use))
    rng = random.Random(9)
    pats = [rng.getrandbits(32) if i % 2 else (rng.getrandbits(1) << 31) | (rng.randint(100, 140) << 23)
            | rng.getrandbits(23) for i in range(100000)]       # half anywhere, half near E4M3's exponents
    emitted('encode of random bit patterns', lambda e, x: fp8soft.encode(e, x, 2, 1), 'f32', 2, pats,
            [fp8soft.reference_encode(fvalue(b, 32)) for b in pats], False)

    # the evaluator itself stops on an instruction it does not know, rather than passing it by
    e = fp8soft.Emit()
    e.op('OpBitwiseAnd', 'u32', 0, '%in', '%in')
    try:
        run_emitted(e, {'%in': (e.mat('u32', 0), [1])})
        check('evaluator stops on an unknown instruction', False)
    except EvalError:
        pass
    print('fsr4fi rewrite: %d failures%s' % (bad, '' if TOOLS else ' (assembled checks skipped)'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
