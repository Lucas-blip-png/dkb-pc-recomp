"""The three shader rewrites of tools/fsr4fi (fp8rewrite, i64tex_rewrite, halfimage_rewrite) on small modules written
here, and the 8-bit float reference of fp8soft against the format's definition.

AMD's frame generation shaders use three things a driver may not take: 8-bit float matrices, a sampled image declared
with a 64-bit integer type, and images declared with a 16-bit float type. Each rewrite handles the shapes those
shaders use and must stop, naming the instruction, on any other use: a shape passed through unchanged would compile
and compute something else. Checked for each: the constructs are gone, a second run finds nothing to do, a module
without the construct is left alone, and an unknown use is an error. With spirv-as and spirv-val on PATH the results
are also assembled and validated; without them that part is skipped and said so.

Usage: python tests/fsr4fi_rewrite_test.py
"""
import random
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
    print('fsr4fi rewrite: %d failures%s' % (bad, '' if TOOLS else ' (assembled checks skipped)'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
