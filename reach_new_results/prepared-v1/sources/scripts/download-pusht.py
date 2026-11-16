#!/usr/bin/env python3
"""Download and extract the official DINO-WM PushT archive into DATASET_DIR."""
import json
import os
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('DATASET_DIR', str(ROOT / 'data'))).resolve()
URL = 'https://osf.io/download/k2d8w/'
SIZE = 2785304515


def main():
    required = [DATA / 'pusht_noise' / split / name
                for split in ('train', 'val')
                for name in ('states.pth', 'rel_actions.pth', 'velocities.pth',
                             'seq_lengths.pkl', 'obses/episode_000.mp4')]
    if all(p.is_file() for p in required):
        print(f'PushT already present: {DATA / "pusht_noise"}')
        return
    downloads = DATA / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    archive = downloads / 'pusht_noise.zip'
    if not archive.is_file() or archive.stat().st_size != SIZE:
        partial = archive.with_suffix('.zip.partial')
        print(f'Downloading {URL} (2.8 GB)', flush=True)
        urllib.request.urlretrieve(URL, partial)
        if partial.stat().st_size != SIZE:
            raise RuntimeError('Archive size does not match official OSF metadata')
        partial.replace(archive)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not (DATA / item.filename).resolve().is_relative_to(DATA):
                raise RuntimeError(f'Unsafe archive path: {item.filename}')
        z.extractall(DATA)
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise RuntimeError(f'Dataset is incomplete: {missing}')
    (downloads / 'pusht-source.json').write_text(json.dumps(
        {'url': URL, 'size': SIZE, 'osf_file_id': '678ac7164c237c16bedd6129'}, indent=2) + '\n')
    print(f'PushT ready: {DATA / "pusht_noise"}')


if __name__ == '__main__':
    main()
