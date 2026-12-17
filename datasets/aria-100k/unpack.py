"""Verify and unpack the Aria data locally. Requires only Python's standard library."""
from pathlib import Path
import argparse
import hashlib
import json
import lzma
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
DB = '实验/11 十万首曲库/数据/曲谱.sqlite'


def transfer(stream, label, entry, dest=None):
    sha = hashlib.sha256()
    length = 0
    while block := stream.read(1024 * 1024):
        length += len(block)
        if length > entry['bytes']:
            raise ValueError(f'Unexpected size for {label}')
        sha.update(block)
        if dest is not None:
            dest.write(block)
    if length != entry['bytes'] or sha.hexdigest() != entry['sha256']:
        raise ValueError(f'Checksum mismatch for {label}')


def unpack(output, with_db):
    manifest = json.loads((HERE / 'manifest.json').read_text(encoding='utf-8'))
    expected = dict(manifest['files'])
    db = expected.pop(DB)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'{output} exists. Choose an unused --output directory.')
    archives = ['aria-100k.zip']
    if with_db:
        archives.append('scores.sqlite.xz')
    for name in archives:
        with (HERE / name).open('rb') as f:
            transfer(f, name, manifest['archives'][name])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'corpus'
        with zipfile.ZipFile(HERE / archives[0]) as z:
            if sorted(z.namelist()) != sorted(expected):
                raise ValueError('Archive members differ from manifest')
            for name, entry in expected.items():
                path = stage / name
                if not path.resolve().is_relative_to(stage.resolve()):
                    raise ValueError('Unexpected output path')
                path.parent.mkdir(exist_ok=True, parents=True)
                with z.open(name) as source, path.open('xb') as dest:
                    transfer(source, name, entry, dest)
        if with_db:
            with lzma.open(HERE / archives[1], 'rb') as src, (stage / DB).open('xb') as dest:
                transfer(src, DB, db, dest)
        stage.rename(output)
    print(f'Checked and extracted Aria-100k to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE.parents[1] / 'corpus')
    parser.add_argument('--with-db', action='store_true', help='Also extract the filtered SQLite database')
    args = parser.parse_args()
    unpack(args.output.expanduser().absolute(), args.with_db)
