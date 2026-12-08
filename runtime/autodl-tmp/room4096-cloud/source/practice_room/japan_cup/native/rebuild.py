"""Build the local Rust bridge in a new TEMP workspace from immutable Git objects."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
REVISION = '83b3ae13f54fceecbc69e45347176986e3cf074a'
ORIGIN = 'https://github.com/kachi-dev/uma-race-simulator.git'


def git(repo, *args):
    return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()


def patch_quarter_window(upstream):
    spec = json.loads((ROOT / 'data_manifest.json').read_bytes())['community_patch']
    patch = (ROOT / 'first-quarter.patch').read_bytes().replace(b'\r\n', b'\n')
    if sha256(patch).hexdigest() != spec['sha256']:
        raise ValueError('Quarter-window patch digest mismatch')
    for name, hashes in spec['sources'].items():
        path = upstream / name
        data = path.read_bytes().replace(b'\r\n', b'\n')
        if sha256(data).hexdigest() != hashes['before']:
            raise ValueError(f'Unexpected upstream source for patch: {name}')
        path.write_bytes(data)
    subprocess.run(['git', 'apply', '--whitespace=error', '-'], cwd=upstream, input=patch, check=True)
    for name, hashes in spec['sources'].items():
        if sha256((upstream / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != hashes['after']:
            raise ValueError(f'Unexpected patched source: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='optional existing upstream Git object store')
    parser.add_argument('--offline', action='store_true', help='use local source and an already populated Cargo cache')
    parser.add_argument('--output', type=Path, default=ROOT / 'japan_cup.exe')
    parser.add_argument('--verify-mechanics', action='store_true', help='test the fixed course and same-RNG muted controls; install data first')
    args = parser.parse_args()
    if args.offline and args.source is None:
        parser.error('--offline needs --source')
    rust = subprocess.check_output(['rustc', '-vV'], text=True)
    if 'host: x86_64-pc-windows-msvc' not in rust:
        raise RuntimeError('Use the Windows x64 MSVC toolchain')
    with tempfile.TemporaryDirectory(prefix='japan-cup-build-') as tmp:
        build = Path(tmp)
        repo = args.source
        if repo is None:
            repo = build / 'git'
            subprocess.run(['git', 'init', '--quiet', repo], check=True)
            git(repo, 'remote', 'add', 'origin', ORIGIN)
            git(repo, 'fetch', '--depth=1', '--filter=blob:none', 'origin', REVISION)
        if git(repo, 'rev-parse', REVISION + '^{commit}') != REVISION:
            raise RuntimeError('Upstream revision mismatch')
        paths = git(repo, 'ls-tree', '-r', '--name-only', REVISION, 'src').splitlines()
        library = [p for p in paths if p.endswith('.rs') and not p.startswith('src/bin/')]
        archive = build / 'source.tar'
        git(repo, 'archive', '--format=tar', '-o', str(archive), REVISION, 'Cargo.toml', 'LICENSE', *library)
        with tarfile.open(archive) as tar:
            tar.extractall(build / 'upstream', filter='data')
        patch_quarter_window(build / 'upstream')
        for name in ('Cargo.toml', 'Cargo.lock', 'data_manifest.json'):
            shutil.copyfile(ROOT / name, build / name)
        shutil.copytree(ROOT / 'src', build / 'src')
        env = {**os.environ, 'RUSTFLAGS': '-C target-feature=+crt-static'}
        command = ['cargo', 'build', '--release', '--locked', '--bin', 'japan_cup']
        if args.offline:
            command.append('--offline')
        subprocess.run(command, cwd=build, env=env, check=True)
        if args.verify_mechanics:
            test = ['cargo', 'test', '--release', '--locked', '--bin', 'japan_cup']
            if args.offline:
                test.append('--offline')
            subprocess.run([*test, '--', '--nocapture'], cwd=build, env=env, check=True)
        # Stage on the destination volume. Do not transfer a TEMP directory's ACL.
        dest = args.output.resolve()
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as out:
            stage = Path(out.name)
        try:
            shutil.copyfile(build / 'target/release/japan_cup.exe', stage)
            stage.replace(dest)
        finally:
            stage.unlink(missing_ok=True)
    print(dest)


if __name__ == '__main__':
    main()
