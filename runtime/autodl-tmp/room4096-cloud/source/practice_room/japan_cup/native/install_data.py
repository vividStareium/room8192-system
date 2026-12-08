"""Install the fixed public data separately; race evaluation itself is offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / 'data_manifest.json').read_bytes())


def checked(blob, expected):
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f'Data SHA-256 mismatch; expected {expected}')
    return blob


def acquire(path, url):
    if path is not None:
        return path.read_bytes()
    with urllib.request.urlopen(url, timeout=45) as response:
        return response.read(4 * 1024 * 1024)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-data-dir', type=Path, help='optional pinned local source of the five Global files')
    parser.add_argument('--alpha-file', type=Path, help='optional pinned local Alpha JSON')
    args = parser.parse_args()
    target = Path(os.environ['LOCALAPPDATA']) / 'UmaLegendAgent' / 'JapanCup' / MANIFEST['engine_revision'] / 'data'
    pending = {}
    for name, digest in MANIFEST['files'].items():
        file = target / name
        if file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest:
            continue
        if name == 'alpha_selected.json':
            data = checked(acquire(args.alpha_file, MANIFEST['alpha_origin']), MANIFEST['alpha_sha256'])
            all_rows = json.loads(data)
            rows = {str(k): all_rows[str(k)] for k in MANIFEST['alpha_ids']}
            blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode('ascii')
        else:
            source = args.upstream_data_dir / name if args.upstream_data_dir else None
            blob = acquire(source, MANIFEST['data_origin'] + name)
        pending[file] = checked(blob, digest)
    for file, blob in pending.items():
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as stream:
            staged = Path(stream.name)
            stream.write(blob)
        try:
            staged.replace(file)
        finally:
            staged.unlink(missing_ok=True)
    for name, digest in MANIFEST['files'].items():
        checked((target / name).read_bytes(), digest)
    print(f'{len(MANIFEST["files"])} files verified; {len(pending)} installed: {target}')


if __name__ == '__main__':
    main()
