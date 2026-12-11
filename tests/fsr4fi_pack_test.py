"""tools/fsr4fi/mkpack.py on a recording this test writes itself: the plan it produces, and the recordings it refuses.

mkpack.py turns a recording of AMD's frame generation library into the pack runtime/vk_fsr4fi.c replays for ever. Two
of its rules rest on assumptions about the library: that all frames of one parity run the same operations, and that
the tensor-size block is one constant. A recording that breaks either must be refused, not packed. The recording here
has four frames of four small pipelines with made-up contents (nothing of AMD's), so the test needs no GPU and no
game file.

weights.bin holds the recorded weights followed by their 16-bit copy (checked for all 256 bytes), the plan sizes the
buffer for both, and weights that the copy cannot be addressed for are refused. With spirv-as and spirv-dis on PATH,
pass 0 is an 8-bit float pass (a module of tests/fsr4fi_rewrite_test.py) that loads its weights at binding 0: the
pack's shader must be the rewrite that reads the copy, and the check against the recorded run must use the rewrite
without it. Without those tools that part is skipped and said so.

A pack folder inside the repository but outside build/ is refused before anything is written: a case table of folders
on a made-up repository root (mkpack.pack_folder_allowed), and make_pack itself into this repository's tools/fsr4fi.

Usage: python tests/fsr4fi_pack_test.py
"""
import math
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'fsr4fi'))
sys.path.insert(0, str(ROOT / 'tests'))
import fp8rewrite  # noqa: E402
import fp8soft  # noqa: E402
import fsr4fi_rewrite_test as rewrite_test  # noqa: E402
import mkpack  # noqa: E402

EMPTY_MODULE = struct.pack('<5I', 0x07230203, 0x00010600, 0, 1, 0)
TENSOR, DILATE, FWDMV, FRAME = 0, 1472, 1552, 1696
SPLAT = (1776, 1840, 1904)
# Pass 0 as an 8-bit float pass when the SPIR-V tools are there: two weight loads from binding 0, inside the 64 words
# of the recorded weights.
FP8_PASS = rewrite_test.assemble(rewrite_test.buffers_module(
    '      %ia_hi = OpConstant %uint 1\n      %ia_lo = OpConstant %uint 2\n         %ib = OpConstant %uint 9\n'
    '         %sa = OpConstant %uint 3\n         %sb = OpConstant %uint 3\n',
    rewrite_test.LOADS.replace('IT', '%uint').replace('LA', '%uint_0').replace('LB', '%uint_1')), False) \
    if rewrite_test.TOOLS else None


def trace(frames=4, hudless=(), spoil=None):
    """The trace of a recording. hudless: the frames with a HUD-less picture. spoil: one named fault."""
    t = ['buffer B0 size=4096 usage=0x13', 'buffer B1 size=640 usage=0x23',
         'buffer B2 size=%d usage=0x33' % (255 if spoil == 'size' else 256),
         'buffer B3 size=16 usage=0x33', 'buffer B4 size=2 usage=0x33']
    shapes = [(83, 8, 4)] * 5 + [(101, 8, 4)] * 4 + [(83, 8, 4), (37, 24, 12), (100, 8, 4), (16, 1, 1), (37, 1, 1)]
    for i, (fmt, w, h) in enumerate(shapes):
        t.append('image I%d format=%d %dx%dx1 mips=1 layers=1 usage=0xf' % (i, fmt, w, h))
    layouts = {0: 'b320:t0:n1:S0 b0:t7:n1 b1:t2:n1 b2:t2:n1 b7:t2:n1 b128:t7:n1 b129:t3:n1 b256:t6:n1 b257:t6:n1',
               191: 'b320:t0:n1:S1 b0:t2:n1 b1:t2:n1 b128:t3:n1 b256:t6:n1',
               192: 'b320:t0:n1:S2 b0:t2:n1 b128:t3:n1 b256:t6:n1',
               193: 'b320:t0:n1:S3 b0:t2:n1 b128:t3:n1 b256:t6:n1'}
    for i, n in enumerate(sorted(layouts)):
        t.append('sampler S%d mag=0 min=0 mip=0 u=2 v=2 w=2 minlod=0 maxlod=1000 aniso=0 cmp=0 border=1' % i)
        t.append('dsl L%d flags=0x0 %s' % (n, layouts[n]))
        t.append('pipeline-layout PL%d push=0 sets=L%d' % (n, n))
        t.append('pipeline %d entry=%s layout=PL%d flags=0x0 stageflags=0x0 subgroup=%d spec=0 chain=[%s] swapped=0'
                 % (n, 'main' if n else 'pass0', n, 0 if n else 32, '' if n else 's1000225001,'))
    for k in range(frames):
        a, b = ('I5', 'I7') if k % 2 == 0 else ('I6', 'I8')
        scene = 'Hhudless' if k in hudless else 'Hpresent'
        ui = 'Hpresent' if k in hudless else 'I13'
        t.append('frame %d' % k)
        if k == 0:
            t.append('copy-buffer B3 -> B2 regions=1 first: 0 -> 0 size 256')
        t.append('dispatch pipe-191-main.spv grid=1,1,1 dyn=[] s0.b0=r:Hmotion s0.b1=r:Hdepth s0.b128=rw:I2 '
                 's0.b256=buf6:B0+%d/80' % DILATE)
        t.append('clear %s to 0x0 0x0 0x%x 0x1' % (a, 0xe3 if spoil != 'clear' else 0))
        if spoil == 'clear' and k == 1:
            t[-1] = 'clear %s to 0x1 0x0 0x0 0x0' % a
        d = 'dispatch pipe-%d-main.spv grid=1,1,1 dyn=[] s0.b0=r:%s s0.b128=rw:%s s0.b256=buf6:B0+%d/%d'
        t.append(d % (192, 'I2', a, SPLAT[0], 64))
        t.append(d % (193, a, 'I9', FWDMV, 144))
        t.append(d % (192, 'I9', b, SPLAT[1], 64))
        t.append(d % (192, 'I2', a, SPLAT[2], 64))
        t.append('copy-image I2 -> I3 regions=1 8x4')
        tensor = TENSOR if not (spoil == 'tensor' and k == 3) else 2048
        grid = '3,2,1' if not (spoil == 'parity' and k == 3) else '3,3,1'
        history = 'I10' if not (spoil == 'binding' and k == 2) else 'I9'
        b0, b7 = 'buf7:B2+0/18446744073709551615', 'r:' + ui       # the weights, the picture with the HUD
        if spoil == 'weights2' and k % 2:           # the odd frames bind the weights at another binding
            b0, b7 = b7, b0
        t.append('dispatch pipe-000-pass0.spv grid=%s dyn=[] s0.b0=%s s0.b1=r:%s s0.b2=r:%s s0.b7=%s '
                 's0.b128=buf7:B1+0/18446744073709551615 s0.b129=rw:Hout s0.b256=buf6:B0+%d/80 s0.b257=buf6:B0+%d/1472'
                 % (grid, b0, history, scene, b7, FRAME, tensor))
        t.append('copy-image %s -> I10 regions=1 24x12' % scene)
        if spoil == 'elsewhere' and k == 2:
            t[-1] = 'copy-image %s -> I10 regions=1 24x11' % scene
    if spoil == 'line':
        t.append('teleport I3')
    return '\n'.join(t) + '\n'


def recording(folder, **kw):
    folder.mkdir()
    (folder / 'trace.log').write_text(trace(**kw))
    b0 = bytearray(4096)
    b0[TENSOR:TENSOR + 1472] = bytes(range(256)) * 5 + bytes(192)
    b0[2048:2048 + 1472] = bytes(1472)                    # a different tensor block, for the spoiled recording
    for off, (amount, uv) in zip(SPLAT, ((1.0, 0), (0.5, 1), (0.5, 0))):
        struct.pack_into('<fi', b0, off + 16, amount, uv)
    (folder / 'buf-0.raw').write_bytes(b0)
    (folder / 'buf-2.raw').write_bytes(bytes(range(255 if kw.get('spoil') == 'size' else 256)))
    (folder / 'buf-4.raw').write_bytes(b'\x7f\x7f')
    for n, entry in ((0, 'pass0'), (191, 'main'), (192, 'main'), (193, 'main')):
        (folder / ('pipe-%03d-%s.spv' % (n, entry))).write_bytes(EMPTY_MODULE)
        (folder / ('final-%03d.spv' % n)).write_bytes(EMPTY_MODULE)
    if FP8_PASS:
        # pass 0 loads 8-bit float weights from binding 0; the recorded run compiled the rewrite without the copy
        (folder / 'pipe-000-pass0.spv').write_bytes(FP8_PASS)
        (folder / 'final-000.spv').write_bytes(rewritten(FP8_PASS))
    return str(folder)


def rewritten(module, binding=None, copy_at=None):
    """fp8rewrite's output for a module, without or with the copy."""
    with tempfile.TemporaryDirectory() as t:
        src, dst = Path(t) / 'in.spv', Path(t) / 'out.spv'
        src.write_bytes(module)
        fp8rewrite.rewrite_file(str(src), str(dst), binding, copy_at)
        return dst.read_bytes()


def frame_list(a, b, marked):
    scene, ui = ('Hscene', 'Hui') if marked else ('Hpresent', 'I13')
    return ['dispatch 191 1 1 1 0=Hmotion 1=Hdepth 128=I2 256=dilate', 'clear ' + a,
            'dispatch 192 1 1 1 0=I2 128=%s 256=splat0' % a, 'dispatch 193 1 1 1 0=%s 128=I9 256=fwdmv' % a,
            'dispatch 192 1 1 1 0=I9 128=%s 256=splat1' % b, 'dispatch 192 1 1 1 0=I2 128=%s 256=splat2' % a,
            'copy I2 I3 8 4',
            'dispatch 0 3 2 1 0=weights 1=I10 2=%s 7=%s 128=scratch 129=Hout 256=frame 257=tensor' % (scene, ui),
            'copy %s I10 24 12' % scene]


def expected(marked):
    fmts = [83] * 5 + [101] * 4 + [83, 37, 100, 16, 37]
    dims = [(8, 4)] * 10 + [(24, 12), (8, 4), (1, 1), (1, 1)]
    p = ['fsr4fi-pack 1', 'size 24 12', 'sampler S0 0 0 2']
    p += ['image I%d %d %d %d' % (i, f, w, h) for i, (f, (w, h)) in enumerate(zip(fmts, dims))]
    p += ['buffer scratch 640', 'buffer weights 768 weights.bin', 'imagedata I12 i12.bin', 'const tensor tensor.bin']
    p += ['standin Hui I13'] if marked else []
    p += ['pipeline 0 p000.spv pass0 32 320:0:S0 0:7 1:2 2:2 7:2 128:7 129:3 256:6 257:6',
          'pipeline 191 p191.spv main 0 320:0:S0 0:2 1:2 128:3 256:6',
          'pipeline 192 p192.spv main 0 320:0:S0 0:2 128:3 256:6',
          'pipeline 193 p193.spv main 0 320:0:S0 0:2 128:3 256:6']
    return p + ['list 0'] + frame_list('I5', 'I7', marked) + ['list 1'] + frame_list('I6', 'I8', marked)


def folder_rows(check):
    """Where a pack may be written (mkpack.pack_folder_allowed): outside the repository, or inside it under build/
    only. One check per row of the case table, on a made-up repository root, then make_pack itself into a refused
    folder of this repository, which must raise and leave nothing there."""
    allowed = getattr(mkpack, 'pack_folder_allowed', None)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        root, outside = t / 'root', t / 'outside'
        for d in (root / 'build' / 'a', root / 'x', root / 'tools' / 'fsr4fi', outside):
            d.mkdir(parents=True)
        rows = [('outside the repository', outside / 'pack', True),
                ('<root>/build/x', root / 'build' / 'x', True),
                ('<root>/build/a/b', root / 'build' / 'a' / 'b', True),
                ('<root>/build itself', root / 'build', True),
                ('<root>', root, False),
                ('<root>/x', root / 'x', False),
                ('<root>/tools/fsr4fi/out', root / 'tools' / 'fsr4fi' / 'out', False),
                ('<root>/buildx, a name that only starts with build', root / 'buildx', False),
                ('<root>/build/../x', str(root / 'build') + '/../x', False)]
        try:
            (outside / 'link').symlink_to(root / 'x', target_is_directory=True)
            rows.append(('a symlink outside the repository that points into <root>/x', outside / 'link', False))
        except OSError as x:          # Windows without the right to make links
            print('fsr4fi pack: no symbolic link could be made (%s); that row was SKIPPED' % x)
        for name, out, want in rows:
            got = allowed(str(out), str(root)) if allowed else None
            check('pack folder: %s' % name, got is want, '(allowed: %s, expected %s)' % (got, want))
    # End to end: a good recording packed into a folder of this repository outside build/.
    with tempfile.TemporaryDirectory() as t:
        cap = recording(Path(t) / 'good')
        out = ROOT / 'tools' / 'fsr4fi' / ('pack-refused-%d' % os.getpid())
        try:
            try:
                mkpack.make_pack(cap, str(out), None)
            except mkpack.PackError as x:
                check('make_pack into <repository>/tools/fsr4fi', 'build/' in str(x), '(refused, but with: %s)' % x)
            else:
                check('make_pack into <repository>/tools/fsr4fi', False, '(packed, expected a refusal)')
            check('make_pack leaves nothing in a refused folder', not out.exists())
        finally:                      # a pack written there by a failing make_pack must not stay in the checkout
            shutil.rmtree(out, ignore_errors=True)


def main():
    bad = 0

    def check(name, ok, detail=''):
        nonlocal bad
        if not ok:
            bad += 1
            print('FAIL: %s %s' % (name, detail))

    def refused(name, words, cap, hud=None):
        with tempfile.TemporaryDirectory() as out:
            try:
                mkpack.make_pack(cap, out, hud)
            except mkpack.PackError as x:
                check(name, words in str(x), '(refused, but with: %s)' % x)
            else:
                check(name, False, '(packed, expected a refusal)')

    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        good = recording(t / 'good')
        for marked, hud in ((False, None), (True, recording(t / 'hud', hudless=(0, 1, 3)))):
            out = t / ('pack%d' % marked)
            r = mkpack.make_pack(good, str(out), hud)
            got = (out / 'plan.txt').read_text().splitlines()
            want = expected(marked)
            diff = [(i, a, b) for i, (a, b) in enumerate(zip(got, want)) if a != b]
            check('plan, HUD-less marked %d' % marked, got == want, '%d lines against %d, first difference %s'
                  % (len(got), len(want), diff[:1]))
            check('files', (out / 'i12.bin').read_bytes() == b'\x7f\x7f'
                  and (out / 'tensor.bin').read_bytes() == bytes(range(256)) * 5 + bytes(192)
                  and (out / 'p191.spv').read_bytes() == EMPTY_MODULE)
            # weights.bin: the 256 recorded bytes (every byte value), then each as a 16-bit float
            w = (out / 'weights.bin').read_bytes()
            copy = struct.unpack('<256e', w[256:]) if len(w) == 768 else ()
            check('weights: the bytes, then their 16-bit copy', w[:256] == bytes(range(256)) and len(copy) == 256
                  and all(struct.pack('<e', v) == struct.pack('<e', fp8soft.reference_decode(b))
                          for b, v in enumerate(copy)), '%d bytes' % len(w))
            check('weights: 0x7F, 0xFF and 0x80 are 480, -480 and -0', copy[0x7F] == 480.0 and copy[0xFF] == -480.0
                  and copy[0x80] == 0.0 and math.copysign(1.0, copy[0x80]) == -1.0 if copy else False)
            check('report', r == {'pipelines': 4, 'verified': 4, 'copying': 1 if FP8_PASS else 0,
                                  'operations': [9, 9], 'hudless': marked}, str(r))
            if FP8_PASS:
                p0 = (out / 'p000.spv').read_bytes()
                check('pass 0 loads the decoded weights (binding 0, copy at word 64)',
                      p0 == rewritten(FP8_PASS, 0, 64) and p0 != rewritten(FP8_PASS))
        # The assumptions the runtime replays on: one list per parity, one tensor block.
        refused('a frame off its parity list', 'frame 3 does not run the list of frame 1',
                recording(t / 'parity', spoil='parity'))
        refused('a tensor block that changes', 'tensor-size block differs', recording(t / 'tensor', spoil='tensor'))
        refused('three frames', '4 or more are needed', recording(t / 'three', frames=3))
        refused('a clear to a value', 'other than zero', recording(t / 'clear', spoil='clear'))
        refused('an unknown trace line', 'unknown trace line', recording(t / 'line', spoil='line'))
        refused('a second recording without the picture', 'attaches no HUD-less picture', good, recording(t / 'nohud'))
        refused('a second recording that differs elsewhere', 'the two recordings differ', good,
                recording(t / 'hud2', hudless=(0, 1, 2, 3), spoil='elsewhere'))
        refused('a second recording with another binding', 'the two recordings differ', good,
                recording(t / 'hud4', hudless=(0, 1, 2, 3), spoil='binding'))
        refused('a second recording of another length', 'number of frames', good,
                recording(t / 'hud3', frames=6, hudless=(1, 2)))
        # A shader that is not what the recorded run compiled.
        odd = recording(t / 'final')
        (Path(odd) / 'final-192.spv').write_bytes(EMPTY_MODULE + struct.pack('<I', 0x00010000 | 0))
        refused('a shader unlike the recorded run', 'pipeline 192: our rewrite is not the shader', odd)
        same = recording(t / 'same')
        s = (Path(same) / 'trace.log').read_text().replace('I6', 'I5').replace('I8', 'I7')
        (Path(same) / 'trace.log').write_text(s)
        refused('two identical lists', 'the two lists are identical', same)
        # The weights copy: addressed by word, and redirected at one binding per pipeline.
        refused('weights not a whole number of words', 'not a whole number of 32-bit words',
                recording(t / 'size', spoil='size'))
        refused('weights at two bindings of one pipeline', 'pipeline 0 binds the weights at 2 bindings',
                recording(t / 'weights2', spoil='weights2'))
        if FP8_PASS:
            other = recording(t / 'final0')
            (Path(other) / 'final-000.spv').write_bytes(rewritten(FP8_PASS, 0, 64))
            refused('a recording of the rewrite with the copy', 'pipeline 0: our rewrite is not the shader', other)
        else:
            print('fsr4fi pack: spirv-as, spirv-val or spirv-dis is not on PATH; the 8-bit float pass was SKIPPED')
    folder_rows(check)
    # needs(): which modules go through the text rewrites
    hdr = [0x07230203, 0x00010600, 0, 9, 0]
    f8 = struct.pack('<8I', *hdr, (3 << 16) | 22, 1, 8)
    i64s = struct.pack('<18I', *hdr, (4 << 16) | 21, 1, 64, 0, (9 << 16) | 25, 2, 1, 1, 0, 0, 0, 1, 0)
    i64w = struct.pack('<18I', *hdr, (4 << 16) | 21, 1, 64, 0, (9 << 16) | 25, 2, 1, 1, 0, 0, 0, 2, 0)
    check('needs', (mkpack.needs(EMPTY_MODULE), mkpack.needs(f8), mkpack.needs(i64s), mkpack.needs(i64w))
          == (set(), {'fp8'}, {'i64'}, set()))
    print('fsr4fi pack: %d failures' % bad)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
