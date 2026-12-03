"""Create a checksummed release archive without changing retained measurements."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def retained_files(root):
    for path in sorted((root / 'results').rglob('*')):
        relative = path.relative_to(root)
        if (path.is_symlink() or not path.is_file()
                or any(part == '__pycache__' or part.startswith('slurm-watcher-')
                       for part in relative.parts)
                or path.suffix in ['.pyc', '.lock', '.log']):
            continue
        yield path


def normalized(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    info.mtime = 0
    info.mode = 0o644
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / '.local/releases')
    parser.add_argument('--name', default='characterization-2026-11-13')
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in ['', '.', '..']:
        parser.error('Name must be a filename without directory components')
    paths = list(retained_files(ROOT))
    if not paths:
        parser.error('No retained results found')
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / (args.name + '.tar.gz')
    manifest = dict(
        created_at=datetime.now(timezone.utc).isoformat(),
        checkout_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        checkout_dirty=bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT)),
        note='Per-run source snapshots and executed hashes identify measurement code; checkout commit alone does not.',
        excluded=['Slurm stdout logs', 'Codex watcher state', 'bytecode', 'locks',
                  'weights', 'datasets', 'environments', 'caches'],
        files=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=digest(p)) for p in paths])
    payload = (json.dumps(manifest, indent=2) + '\n').encode()
    with archive.open('wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode='w|') as bundle:
            info = tarfile.TarInfo('CHARACTERIZATION-MANIFEST.json')
            info.size = len(payload)
            bundle.addfile(normalized(info), io.BytesIO(payload))
            for path in paths:
                bundle.add(path, arcname=str(path.relative_to(ROOT)), recursive=False, filter=normalized)
    # Read the archive back and verify every byte against the original inventory.
    expected = {entry['path']: entry for entry in manifest['files']}
    with tarfile.open(archive, 'r:gz') as bundle:
        names = bundle.getnames()
        assert len(names) == len(expected) + 1 and len(set(names)) == len(names)
        for member in bundle:
            if member.name == 'CHARACTERIZATION-MANIFEST.json':
                continue
            entry = expected[member.name]
            assert member.isfile() and member.size == entry['bytes']
            stream = bundle.extractfile(member)
            value = hashlib.sha256()
            for block in iter(lambda: stream.read(2**20), b''):
                value.update(block)
            assert value.hexdigest() == entry['sha256'], member.name
    checksums = args.output / 'SHA256SUMS'
    checksums.write_text(f'{digest(archive)}  {archive.name}\n')
    print(json.dumps(dict(archive=str(archive), bytes=archive.stat().st_size,
                          retained_files=len(paths), checksums=str(checksums), verified=True)))


if __name__ == '__main__':
    main()
