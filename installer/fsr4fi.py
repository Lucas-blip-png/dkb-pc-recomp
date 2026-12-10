"""The pack of AMD FSR 4 frame generation (frame_gen_by = fsr4, runtime/vk_fsr4fi.c), made on the player's machine from
AMD's frame generation DLL file (installer/fsr4.py FG_FILE) and this repository's description of exactly that file
(tools/fsr4fi/desc/, written by tools/fsr4fi/describe.py) by tools/fsr4fi/static.py. Nothing of AMD's is in this
project: setup's step dkb_fsr4fi (installer/bananza.py Fsr4fi) fetches the file from AMD's repository after the user
accepts AMD's license, into setup's work folder, since nothing loads it.

The pack is the folder fsr4fi-pack beside the game, which the game reads when the fsr4fi_pack setting is empty. Setup
makes it only where it made the pack before or where there is none: a folder it did not make (a pack made by hand from
a recording, tools/fsr4fi/mkpack.py) is never touched (owner()).
"""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

from . import fsr4

PACK = 'fsr4fi-pack'
CACHE = 'pipelines.cache'   # the game's pipeline cache in the pack folder (runtime/vk_fsr4fi.c, CACHE_NAME)
WORK = 'fsr4fi'             # the folder of the DLL file under setup's work folder

_static = {}


def static(tools):
    """tools/fsr4fi/static.py of the tools folder (the layout's tools/), loaded once under a name of its own."""
    path = (Path(tools) / 'fsr4fi' / 'static.py').resolve()
    if path not in _static:
        spec = importlib.util.spec_from_file_location('dkb_fsr4fi_static', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _static[path] = module
    return _static[path]


def description_path(tools):
    """The description of fsr4.FG_FILE: tools/fsr4fi/desc/fg-<first 12 hex digits of its SHA-256>.json, the name
    tools/fsr4fi/static.py description_path gives."""
    return Path(tools) / 'fsr4fi' / 'desc' / f'fg-{fsr4.FG_FILE[3][:12]}.json'


def load_description(tools):
    """The description as a dict, or None when it is missing, unreadable or not one (no pack list)."""
    try:
        desc = json.loads(description_path(tools).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return desc if isinstance(desc, dict) and isinstance(desc.get('pack'), dict) else None


def description_digest(tools):
    """SHA-256 of the description file, or 'none': part of the step's key, so a new description makes the pack again."""
    try:
        return hashlib.sha256(description_path(tools).read_bytes()).hexdigest()
    except OSError:
        return 'none'


def owner(pack, record):
    """Who made the folder pack: 'none' (no folder), 'setup' or 'hand'. record: the step's record in dkb-install.json.

    It is setup's when the record lists the files setup made there ('files') and the folder holds no other name but
    the game's pipeline cache. Assumption: a folder holding only names setup wrote is the pack setup made, changed or
    not, and is made again; a folder with any other file (plan.txt of a pack made from a recording), a link, or a folder
    setup never recorded is someone else's and is left alone."""
    if not os.path.lexists(pack):
        return 'none'
    files = (record or {}).get('files')
    if not isinstance(files, dict) or Path(pack).is_symlink() or not Path(pack).is_dir():
        return 'hand'
    try:
        names = {p.name for p in Path(pack).iterdir()}
    except OSError:
        return 'hand'
    return 'setup' if names <= set(files) | {CACHE} else 'hand'


def matches(tools, pack, desc):
    """True when every file the description lists is in the folder pack with the description's SHA-256 (the generator
    word of a SPIR-V module zeroed, tools/fsr4fi/describe.py pack_hash). Reads every file."""
    pack_hash = static(tools).describe.pack_hash
    try:
        return all(pack_hash(name, (Path(pack) / name).read_bytes()) == sha for name, sha in desc['pack'].items())
    except OSError:
        return False


def place_license(work, dest):
    """Copies AMD's license (fsr4.LICENSE), fetched into work, beside the game: its MIT part asks that the notice go
    with copies, and the pack holds parts of the DLL file. Raises fsr4.FetchError."""
    name = fsr4.LICENSE[1]
    part = Path(dest) / (name + '.part')
    try:
        shutil.copyfile(Path(work) / name, part)
        os.replace(part, Path(dest) / name)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise fsr4.FetchError(name, str(e)) from e
