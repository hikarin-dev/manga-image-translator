'''
Vendors Koharu's pipeline code at the pinned commit.

    python tools/vendor.py <path to a koharu-rs/koharu clone>
        Copies every file in FILES from the pinned commit into vendor/, then
        applies patches/. Fails if the clone lacks the commit or a patch does
        not apply; nothing is left half-patched (vendor/ is rebuilt whole).

    python tools/vendor.py <clone> --refresh-patches
        Rewrites patches/ from the difference between the pinned files and
        vendor/ as it stands, and local/ from the files of vendor/ that are
        not upstream's: run it after editing a file in vendor/.

vendor/ is upstream's files with patches/ applied, plus the files of local/
(ours, at the same paths: the modules that call a stage's own functions from
inside it, so those functions' visibility is not widened by patch).

A file is read from the commit itself (`git show`), so the clone's checked-out
branch and line endings do not matter. Moving the pin: change PIN, run the
first form, fix what no longer applies, run the second.
'''

import argparse
import difflib
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

PIN = '3fb220a6c3e265e765d95dfd14d155b0a2f23779'  # 0.117.3, 2026-12-09

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / 'vendor'
PATCHES = ROOT / 'patches'
LOCAL = ROOT / 'local'

# Upstream path -> path under vendor/. A path ending in '/' is a whole
# directory of tracked files.
FILES = {
    'LICENSE-APACHE': 'LICENSE-APACHE',
    'LICENSE-MIT': 'LICENSE-MIT',
    'crates/koharu-leptonica/': 'koharu-leptonica/',
    'crates/koharu-scene/': 'koharu-scene/',
    'crates/koharu-ml/Cargo.toml': 'koharu-ml/Cargo.toml',
    'crates/koharu-ml/src/lib.rs': 'koharu-ml/src/lib.rs',
    'crates/koharu-ml/src/koharu_layout_highres/layout.rs': 'koharu-ml/src/koharu_layout_highres/layout.rs',
    'crates/koharu-ml/src/koharu_layout_highres/measure.rs': 'koharu-ml/src/koharu_layout_highres/measure.rs',
    'crates/koharu-ml/src/koharu_layout_highres/mod.rs': 'koharu-ml/src/koharu_layout_highres/mod.rs',
    'crates/koharu-ml/src/koharu_layout_highres/order.rs': 'koharu-ml/src/koharu_layout_highres/order.rs',
    'crates/koharu-ml/src/koharu_layout_highres/outlined.rs': 'koharu-ml/src/koharu_layout_highres/outlined.rs',
    'crates/koharu-ml/src/koharu_layout_highres/processor.rs': 'koharu-ml/src/koharu_layout_highres/processor.rs',
    'crates/koharu-ml/src/koharu_layout_highres/rooms.rs': 'koharu-ml/src/koharu_layout_highres/rooms.rs',
    'crates/koharu-ml/src/koharu_layout_highres/suppress.rs': 'koharu-ml/src/koharu_layout_highres/suppress.rs',
    'crates/koharu-ml/src/lama/mod.rs': 'koharu-ml/src/lama/mod.rs',
    'crates/koharu-ml/src/lama/processor.rs': 'koharu-ml/src/lama/processor.rs',
    'crates/koharu-ml/src/yuzumarker_font_detection/mod.rs': 'koharu-ml/src/yuzumarker_font_detection/mod.rs',
    'crates/koharu-pipeline/': 'koharu-pipeline/',
    'crates/koharu-renderer/': 'koharu-renderer/',
}

# Left out of a whole directory: what only upstream's own program runs (its
# examples need the models and the scheduler), and the scheduling, GPU thread
# and LLM turn code this integration replaces with the server's own.
LEFT_OUT = (
    'crates/koharu-pipeline/examples/',
    'crates/koharu-pipeline/src/gpu.rs',
    'crates/koharu-pipeline/src/pipeline.rs',
    'crates/koharu-pipeline/src/scheduler/',
    'crates/koharu-pipeline/src/stages/translate/conversation.rs',
    'crates/koharu-pipeline/src/stages/translate/model.rs',
    'crates/koharu-pipeline/src/stages/translate/turn.rs',
    'crates/koharu-renderer/examples/',
)


def git(clone: Path, *args: str) -> bytes:
    return subprocess.run(['git', '-C', str(clone), *args], check=True, capture_output=True).stdout


def pinned_files(clone: Path) -> dict:
    '''Each vendored path (under vendor/, posix) and its bytes at the pin.'''
    git(clone, 'cat-file', '-e', f'{PIN}^{{commit}}')
    found = {}
    for source, target in FILES.items():
        if source.endswith('/'):
            listed = git(clone, 'ls-tree', '-r', '--name-only', PIN, source).decode().splitlines()
            if not listed:
                sys.exit(f'{source} holds no files at {PIN}')
            pairs = [(path, target + path[len(source):]) for path in listed if not path.startswith(LEFT_OUT)]
        else:
            pairs = [(source, target)]
        for path, to in pairs:
            found[to] = git(clone, 'show', f'{PIN}:{path}')
    return found


MANIFEST = ROOT / 'Cargo.toml'
BEGIN = '# >>> upstream [workspace.dependencies], external ones (tools/vendor.py writes this block)\n'
END = '# <<< upstream\n'


def _toml(value) -> str:
    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, str):
        return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'
    if isinstance(value, list):
        return '[' + ', '.join(_toml(item) for item in value) + ']'
    return '{ ' + ', '.join(f'{key} = {_toml(item)}' for key, item in value.items()) + ' }'


def sync_manifest(clone: Path) -> None:
    '''Upstream's versions, at the pin, of the external dependencies the
    workspace's crates name, written into Cargo.toml between the markers, so a
    vendored crate resolves what it does upstream.'''
    upstream = tomllib.loads(git(clone, 'show', f'{PIN}:Cargo.toml').decode('utf-8'))['workspace']['dependencies']
    used = set()
    for manifest in [MANIFEST, *VENDOR.glob('*/Cargo.toml'), *(ROOT / 'shims').glob('*/Cargo.toml')]:
        crate = tomllib.loads(manifest.read_text(encoding='utf-8'))
        for table in ('dependencies', 'dev-dependencies', 'build-dependencies'):
            used.update(name for name, spec in crate.get(table, {}).items()
                        if isinstance(spec, dict) and spec.get('workspace'))
    external = sorted(name for name in used if 'path' not in upstream.get(name, {'path': ''}) or isinstance(upstream[name], str))
    missing = sorted(name for name in used if name not in upstream)
    if missing:
        sys.exit('not in upstream\'s workspace dependencies: ' + ', '.join(missing))
    block = ''.join(f'{name} = {_toml(upstream[name])}\n' for name in external)
    manifest = MANIFEST.read_text(encoding='utf-8')
    head, rest = manifest.split(BEGIN)
    tail = rest.split(END)[1]
    MANIFEST.write_text(head + BEGIN + block + END + tail, encoding='utf-8', newline='')


def patch_path(target: str) -> Path:
    return PATCHES / (target + '.patch')


def vendor(clone: Path) -> None:
    files = pinned_files(clone)
    if VENDOR.exists():
        shutil.rmtree(VENDOR)
    for target, content in files.items():
        path = VENDOR / target
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    known = {patch_path(target) for target in files}
    for patch in sorted(PATCHES.rglob('*.patch')):
        if patch not in known:
            sys.exit(f'{patch.relative_to(ROOT)} patches a file that is not vendored')
        # autocrlf off: the vendored files are upstream's bytes, LF.
        applied = subprocess.run(
            ['git', '-c', 'core.autocrlf=false', 'apply', '--whitespace=nowarn', str(patch)],
            cwd=ROOT, capture_output=True, text=True)
        if applied.returncode:
            sys.exit(f'{patch.relative_to(ROOT)} does not apply:\n{applied.stderr}')
    local = [path for path in LOCAL.rglob('*') if path.is_file()]
    for path in local:
        target = VENDOR / path.relative_to(LOCAL)
        if target.exists():
            sys.exit(f'{path.relative_to(ROOT)} is at an upstream file\'s path')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    sync_manifest(clone)
    print(f'vendored {len(files)} files at {PIN}, {len(known & set(PATCHES.rglob("*.patch")))} patched, {len(local)} local')


def refresh(clone: Path) -> None:
    files = pinned_files(clone)
    if PATCHES.exists():
        shutil.rmtree(PATCHES)
    written = 0
    for target, content in files.items():
        current = (VENDOR / target).read_bytes()
        if current == content:
            continue
        name = f'vendor/{target}'
        diff = difflib.unified_diff(
            content.decode('utf-8').splitlines(keepends=True),
            current.decode('utf-8').splitlines(keepends=True),
            f'a/{name}', f'b/{name}')
        path = patch_path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(diff), encoding='utf-8', newline='')
        written += 1
    if LOCAL.exists():
        shutil.rmtree(LOCAL)
    local = [path for path in VENDOR.rglob('*')
             if path.is_file() and 'target' not in path.parts
             and path.relative_to(VENDOR).as_posix() not in files]
    for path in local:
        target = LOCAL / path.relative_to(VENDOR)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    sync_manifest(clone)
    print(f'{written} patches written, {len(local)} local files kept')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('clone', type=Path)
    parser.add_argument('--refresh-patches', action='store_true')
    args = parser.parse_args()
    (refresh if args.refresh_patches else vendor)(args.clone)
