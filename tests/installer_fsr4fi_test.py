"""installer/fsr4fi.py and the setup step dkb_fsr4fi (installer/bananza.py Fsr4fi): the pack of AMD FSR 4 frame
generation made by setup on Linux from AMD's frame generation DLL file. The "DLL" and its description are the ones
tests/fsr4fi_describe_test.py makes (nothing of AMD's), served with a stand-in license by a local HTTP server as the
repository (no network).

The step runs through the installer's own runner (run_steps) with a BananzaContext, so its key and current decide as
in a real setup. Checked: accept fetches the license and the file into the work folder, makes dest/fsr4fi-pack with
static.py, records it and puts the license beside it, and nothing loadable beside the game; a second run is current
and fetches and writes nothing; a new description makes the pack again; verify hashes what current only sizes; off
keeps the pack and its record, and a later accept takes the pack as setup's own; a deleted pack is made again; each
failure (the download, a file of another release, spirv-as or spirv-dis missing, no description, a pack the
description refuses) is a warning, setup goes on, an old pack stays and the next setup tries again; a pack made by hand
is never touched, nor a folder setup made that now holds a file setup never wrote (fsr4fi.owner, row by row); nothing
on Windows or macOS. Also: --fsr4fi in the window's command line and in the setup's help, every text in each language
of the window, and the step's place after dkb_fsr4.
"""
import contextlib
import copy
import hashlib
import http.server
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'tools' / 'fsr4fi'))
import describe  # noqa: E402
import fsr4fi_describe_test as fx  # noqa: E402
from installer import bananza as b  # noqa: E402
from installer import fsr4  # noqa: E402
from installer.events import Reporter  # noqa: E402
from installer.runner import run_steps  # noqa: E402

try:
    from installer import fsr4fi  # noqa: E402
except ImportError:          # before installer/fsr4fi.py exists: every test fails on it
    fsr4fi = None

REAL_PLATFORM = b.fsr4fi_platform   # before any test replaces it
SIZES = [(1920, 1080), (2560, 1440)]
FG_PATH = 'Kits/FidelityFX/signedbin/fg.dll'
LICENSE = b'Stand-in license: MIT for the listed files.\n' * 40
TOOLS = all(shutil.which(t) for t in ('spirv-as', 'spirv-dis'))


def entry(path, name, data):
    return (path, name, len(data), hashlib.sha256(data).hexdigest())


class Handler(http.server.BaseHTTPRequestHandler):
    served = {}
    hits = []

    def do_GET(self):
        path = self.path.split('/', 2)[-1]
        Handler.hits.append(path)
        data = Handler.served.get(path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())} if Path(folder).is_dir() else None


@unittest.skipUnless(TOOLS, 'spirv-as and spirv-dis are not on PATH')
class Fsr4fiStepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Path(tempfile.mkdtemp())
        recs = [fx.pair(cls.base / 'rec', s, seed=5) for s in SIZES]
        cls.dll = cls.base / 'fg.dll'
        fx.fake_dll(cls.dll, recs[0][0], seed=5)
        cls.dll_bytes = cls.dll.read_bytes()
        cls.desc = describe.describe(str(cls.dll), recs)
        cls.desc_path = cls.base / 'desc.json'
        describe.write(cls.desc, cls.desc_path)
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.repo = f'http://127.0.0.1:{cls.server.server_port}/tag/'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        shutil.rmtree(cls.base)

    def setUp(self):
        self.assertIsNotNone(fsr4fi, 'installer/fsr4fi.py cannot be imported')
        Handler.served, Handler.hits = {'docs/license.md': LICENSE, FG_PATH: self.dll_bytes}, []
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)
        self.dest, self.temp = self.dir / 'game', self.dir / 'work'
        self.temp.mkdir()
        self.description = self.desc_path
        for p in (mock.patch.object(fsr4, 'REPO', self.repo),
                  mock.patch.object(fsr4, 'LICENSE', entry('docs/license.md', 'LICENSE-amd.md', LICENSE)),
                  mock.patch.object(fsr4, 'FG_FILE', entry(FG_PATH, 'amd_fidelityfx_framegeneration_vk.dll',
                                                           self.dll_bytes)),
                  mock.patch.object(fsr4fi, 'description_path', side_effect=lambda tools: self.description),
                  mock.patch.object(b, 'fsr4fi_platform', return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def setup(self, choice=None):
        """One setup run of the step: (result, events, the saved state)."""
        out = io.StringIO()
        rep = Reporter(out=out)
        old = b.statefile.load(self.dest, b.STATE)
        layout = SimpleNamespace(release='r1', tools=ROOT / 'tools', root=ROOT, dev=True, dlls=())
        ctx = b.BananzaContext(layout, self.dest, self.temp, rep, SimpleNamespace(), state=old)
        ctx.info = {'from_saved_folder': False}
        b.fsr4fi_choice(ctx.state, choice, rep)
        result = run_steps([b.Fsr4fi()], ctx)
        self.ctx = ctx
        return result, [json.loads(line) for line in out.getvalue().splitlines()], b.statefile.load(self.dest, b.STATE)

    def warnings(self, events):
        return [e['id'] for e in events if e['type'] == 'warning']

    def step_state(self, events):
        return [e['state'] for e in events if e['type'] == 'step' and e['step'] == 'dkb_fsr4fi']

    def pack(self):
        return files(self.dest / fsr4fi.PACK)

    def test_accept_builds_then_current_then_off(self):
        result, events, state = self.setup()
        self.assertEqual((result, self.warnings(events)), ('ok', []))
        self.assertIsNone(self.pack())
        self.assertEqual(Handler.hits, [])                      # not asked for: nothing fetched
        result, events, state = self.setup('accept')
        self.assertEqual((result, self.warnings(events)), ('ok', []), events)
        self.assertEqual(state['fsr4fi'], fsr4.TAG)
        rec = state['steps']['dkb_fsr4fi']
        self.assertTrue(rec['pack'])
        pack = self.pack()
        self.assertEqual(set(pack), set(self.desc['pack']))     # every size of the description
        self.assertTrue(all(describe.pack_hash(n, d) == self.desc['pack'][n] for n, d in pack.items()))
        self.assertEqual(rec['files'], {n: len(d) for n, d in pack.items()})
        self.assertEqual(sorted(p.name for p in self.dest.iterdir()), sorted([fsr4fi.PACK, 'LICENSE-amd.md', b.STATE]))
        self.assertEqual((self.dest / 'LICENSE-amd.md').read_bytes(), LICENSE)
        self.assertEqual((self.temp / 'fsr4fi' / 'amd_fidelityfx_framegeneration_vk.dll').read_bytes(),
                         self.dll_bytes)                         # in the work folder, not beside the game
        self.assertTrue(b.Fsr4fi().verify(self.ctx, rec))
        # a second setup: current, nothing fetched, nothing written
        times = {p.name: p.stat().st_mtime_ns for p in (self.dest / fsr4fi.PACK).iterdir()}
        Handler.hits = []
        result, events, state = self.setup()
        self.assertEqual((result, self.step_state(events), Handler.hits), ('ok', ['skipped'], []))
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in (self.dest / fsr4fi.PACK).iterdir()}, times)
        # a new description (a later setup's) makes the pack again, though the files are as recorded
        self.description = self.dir / 'newer.json'
        describe.write(dict(self.desc, note='a later description'), self.description)
        result, events, state = self.setup()
        self.assertEqual((result, self.step_state(events), self.warnings(events)), ('ok', ['started', 'done'], []))
        self.assertEqual(self.pack(), pack)
        self.description = self.desc_path
        result, events, state = self.setup()
        self.assertEqual((result, self.step_state(events)), ('ok', ['started', 'done']))
        # a byte changed in place: current (sizes) does not see it, verify (hashes) does
        plan = self.dest / fsr4fi.PACK / 'plan-1920x1080.txt'
        plan.write_bytes(plan.read_bytes().replace(b'size 1920 1080', b'size 1920 1081'))
        self.assertTrue(b.Fsr4fi().current(self.ctx, rec))
        self.assertFalse(b.Fsr4fi().verify(self.ctx, rec))
        # off: the pack and the record of who made it stay; accept again takes the pack as setup's own
        result, events, state = self.setup('off')
        self.assertEqual((result, self.warnings(events)), ('ok', []))
        self.assertNotIn('fsr4fi', state)
        self.assertFalse(state['steps']['dkb_fsr4fi']['pack'])
        self.assertEqual(state['steps']['dkb_fsr4fi']['files'], rec['files'])
        self.assertIsNotNone(self.pack())
        Handler.hits = []
        result, events, state = self.setup('accept')
        self.assertEqual((result, self.warnings(events)), ('ok', []), events)
        self.assertEqual(Handler.hits, [])                      # the file in the work folder has the pinned hash
        self.assertEqual(self.pack(), pack)                     # made again: the changed plan is the described one
        # a pack the player deleted is made again
        shutil.rmtree(self.dest / fsr4fi.PACK)
        result, events, state = self.setup()
        self.assertEqual((result, self.warnings(events), self.pack()), ('ok', [], pack))

    def failing(self, warning, prepare=None, old_pack=True):
        """A setup whose step fails: a warning with its own text, setup goes on, an old pack stays, and the next setup
        (with the fault gone) runs the step again and makes the pack."""
        if old_pack:
            self.assertEqual(self.setup('accept')[0], 'ok')
            plan = self.dest / fsr4fi.PACK / 'plan-1920x1080.txt'
            plan.write_bytes(plan.read_bytes() + b'\n')         # another size: not current, the step runs again
            before = self.pack()
        else:
            before = None
        with contextlib.ExitStack() as stack:
            if prepare:
                prepare(stack)
            result, events, state = self.setup('accept')
        self.assertEqual(result, 'ok', events)
        self.assertEqual(self.warnings(events), [warning])
        self.assertFalse(state['steps']['dkb_fsr4fi']['pack'])
        self.assertEqual(self.pack(), before)
        self.assertEqual(self.step_state(self.setup()[1]), ['started', 'done'])   # not current: tried again
        self.assertEqual(set(self.pack()), set(self.desc['pack']))

    def test_download_fails(self):
        del Handler.served[FG_PATH]
        self.failing('warn.dkb_fsr4fi_fetch_failed', lambda s: s.callback(Handler.served.__setitem__, FG_PATH,
                                                                          self.dll_bytes), old_pack=False)

    def test_file_of_another_release(self):
        def other(stack):
            Handler.served[FG_PATH] = self.dll_bytes[:-1] + b'!'
            shutil.rmtree(self.temp / 'fsr4fi')                 # as on a machine that never fetched it
            stack.callback(Handler.served.__setitem__, FG_PATH, self.dll_bytes)
        self.failing('warn.dkb_fsr4fi_fetch_failed', other)

    def test_tools_missing(self):
        def no_tools(stack):
            empty = self.dir / 'empty'
            empty.mkdir()
            stack.enter_context(mock.patch.dict(os.environ, {'PATH': str(empty)}))
        self.failing('warn.dkb_fsr4fi_tools', no_tools)

    def test_no_description(self):
        def gone(stack):
            self.description = self.dir / 'missing.json'
            stack.callback(setattr, self, 'description', self.desc_path)
        self.failing('warn.dkb_fsr4fi_description', gone)

    def test_pack_refused(self):
        def spoiled(stack):
            d = copy.deepcopy(self.desc)
            d['pack']['weights.bin'] = '0' * 64
            self.description = self.dir / 'spoiled.json'
            describe.write(d, self.description)
            stack.callback(setattr, self, 'description', self.desc_path)
        self.failing('warn.dkb_fsr4fi_refused', spoiled)

    def test_hand_made_pack_left_alone(self):
        own = self.dest / fsr4fi.PACK
        own.mkdir(parents=True)
        (own / 'plan.txt').write_text('a pack made from a recording\n')
        result, events, state = self.setup('accept')
        self.assertEqual((result, self.warnings(events)), ('ok', ['warn.dkb_fsr4fi_foreign']))
        self.assertEqual(self.pack(), {'plan.txt': b'a pack made from a recording\n'})
        self.assertEqual(Handler.hits, [])
        self.assertNotIn('files', state['steps']['dkb_fsr4fi'])

    def test_not_on_windows(self):
        with mock.patch.object(b, 'fsr4fi_platform', return_value=False):
            result, events, state = self.setup('accept')
        self.assertEqual((result, self.warnings(events), Handler.hits, self.pack()), ('ok', [], [], None))
        with mock.patch.object(b.sys, 'platform', 'win32'), mock.patch.object(b.os, 'name', 'nt'):
            self.assertFalse(REAL_PLATFORM())
        with mock.patch.object(b.sys, 'platform', 'darwin'):
            self.assertFalse(REAL_PLATFORM())
        with mock.patch.object(b.sys, 'platform', 'linux'):
            self.assertTrue(REAL_PLATFORM())

    def test_setup_pack_with_other_files_left_alone(self):
        # A folder setup made, with a file setup never wrote (a pack made from a recording put in its place): not
        # setup's any more. The game's pipeline cache does not count.
        self.assertEqual(self.setup('accept')[0], 'ok')
        own = self.dest / fsr4fi.PACK
        (own / 'tensor-2560x1440.bin').unlink()                 # not current: the step runs
        (own / 'pipelines.cache').write_bytes(b'cache')
        result, events, state = self.setup()
        self.assertEqual((result, self.warnings(events)), ('ok', []), events)
        self.assertEqual(set(self.pack()), set(self.desc['pack']))
        (own / 'tensor-2560x1440.bin').unlink()
        (own / 'plan.txt').write_text('a pack made from a recording\n')
        before = self.pack()
        result, events, state = self.setup()
        self.assertEqual((result, self.warnings(events)), ('ok', ['warn.dkb_fsr4fi_foreign']))
        self.assertEqual(self.pack(), before)
        self.assertFalse(state['steps']['dkb_fsr4fi']['pack'])
        self.assertIn('files', state['steps']['dkb_fsr4fi'])     # setup's once: the record of it stays

    def test_owner(self):
        # installer/fsr4fi.py owner(), row by row: no folder; no record; record without files; a link; only recorded
        # names (with or without the cache, some missing); another name.
        pack = self.dir / 'p'
        rec = {'files': {'a': 1, 'b': 2}}
        self.assertEqual(fsr4fi.owner(pack, rec), 'none')
        pack.mkdir()
        self.assertEqual(fsr4fi.owner(pack, rec), 'setup')
        (pack / 'a').write_bytes(b'x')
        (pack / fsr4fi.CACHE).write_bytes(b'x')
        self.assertEqual(fsr4fi.owner(pack, rec), 'setup')
        self.assertEqual(fsr4fi.owner(pack, None), 'hand')
        self.assertEqual(fsr4fi.owner(pack, {'pack': False}), 'hand')
        (pack / 'c').write_bytes(b'x')
        self.assertEqual(fsr4fi.owner(pack, rec), 'hand')
        link = self.dir / 'l'
        link.symlink_to(self.dir / 'q', target_is_directory=True)
        self.assertEqual(fsr4fi.owner(link, rec), 'hand')         # a dangling link too: never written through
        (self.dir / 'q').mkdir()
        self.assertEqual(fsr4fi.owner(link, rec), 'hand')
        (self.dir / 'f').write_bytes(b'x')
        self.assertEqual(fsr4fi.owner(self.dir / 'f', rec), 'hand')


class ChoiceTest(unittest.TestCase):
    def test_choice(self):
        self.assertIsNotNone(fsr4fi, 'installer/fsr4fi.py cannot be imported')
        rep = mock.Mock()
        state = {}
        b.fsr4fi_choice(state, 'accept', rep)
        self.assertEqual(state, {'fsr4fi': fsr4.TAG})
        b.fsr4fi_choice(state, None, rep)
        self.assertEqual(state, {'fsr4fi': fsr4.TAG})            # kept
        b.fsr4fi_choice(state, 'off', rep)
        self.assertEqual(state, {})
        state = {'fsr4fi': 'v0.0.1'}                            # accepted for another release: asked again
        b.fsr4fi_choice(state, None, rep)
        self.assertEqual(state, {})
        rep.warning.assert_called_once_with('warn.dkb_fsr4fi_new_release', release=fsr4.TAG)

    def test_pinned_file(self):
        path, name, size, sha = fsr4.FG_FILE
        self.assertEqual(path, 'Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_vk.dll')
        self.assertEqual((name, size), ('amd_fidelityfx_framegeneration_vk.dll', 36806928))
        self.assertEqual(sha, 'd002dabff8c5e71eaa715fc99438cd4dc81230262a7897b16bc402efec3498b4')

    def test_texts(self):
        # Every text the step and the window use, in each language of the window (installer/guilogic.py UI_LANGUAGES).
        ids = ['step.dkb_fsr4fi', 'phase.dkb_fsr4fi.dkb_fetch', 'phase.dkb_fsr4fi.dkb_pack', 'dkb.ui.fsr4fi']
        ids += ['warn.dkb_fsr4fi_' + w for w in ('fetch_failed', 'tools', 'description', 'refused', 'foreign',
                                                  'new_release')]
        ids += ['dkb.ui.fsr4fi_' + w for w in ('title', 'intro', 'loading', 'fetch_failed', 'accept', 'decline')]
        source = (ROOT / 'installer' / 'bananza.py').read_text(encoding='utf-8')
        for id in ids:
            if id.startswith('warn.'):
                self.assertIn(f"'{id}'", source)
        from installer.guilogic import UI_LANGUAGES
        for lang in UI_LANGUAGES:
            texts = json.loads((ROOT / 'installer' / 'text' / f'{lang}.json').read_text(encoding='utf-8'))
            self.assertEqual([i for i in ids if not texts.get(i)], [], lang)

    def test_command_line(self):
        from installer.guilogic import Form
        for choice in ('accept', 'off'):
            cmd = Form(game='bananza', dest='/d', fsr4fi=choice).command('python')
            self.assertEqual(cmd[cmd.index('--fsr4fi') + 1], choice)
        self.assertNotIn('--fsr4fi', Form(game='bananza', dest='/d').command('python'))
        self.assertNotIn('--fsr4fi', Form(game='totk', dest='/d', fsr4fi='accept').command('python'))
        from installer import cli
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as caught:
            cli.main(['--help'])
        self.assertEqual(caught.exception.code, 0)
        plain = re.sub(r'\x1b\[[0-9;]*m', '', out.getvalue())   # Python 3.14's argparse may colour its help
        self.assertIn('--fsr4fi {accept,off}', plain)

    def test_step_order(self):
        ids = [s.id for s in b.all_steps()]
        self.assertEqual(ids[ids.index('dkb_fsr4') + 1], 'dkb_fsr4fi')
        from installer.guilogic import DKB_STEP_ORDER
        self.assertEqual(DKB_STEP_ORDER[DKB_STEP_ORDER.index('dkb_fsr4') + 1], 'dkb_fsr4fi')


if __name__ == '__main__':
    unittest.main()
