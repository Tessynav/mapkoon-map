"""Validate a complete regional artifact and pin an isolated V4 app release."""
import gzip
import hashlib
import json
import struct
import sys
from pathlib import Path

bundle, existing, app, release_file = map(Path, sys.argv[1:5])
map_sha, app_sha = sys.argv[5:7]
manifest = json.loads((bundle / 'index.json').read_text())
reference = json.loads(existing.read_text())
for field in ('lon0', 'lat0', 'kx', 'ky', 'T'):
    if manifest[field] != reference[field]:
        sys.exit(f'Tile grid mismatch: {field}')
if manifest['region'] != 'montreal' or manifest['format'] != 'MK3Q':
    sys.exit('The artifact is not a full Montreal build')

def mesh_ids(index):
    return {f'{x}_{z}' for x, z, _ in index['tiles']}

for expected, actual in ((mesh_ids(reference), mesh_ids(manifest)),
                         (set(reference['net']), set(manifest['net']))):
    missing = expected - actual
    if missing or not actual:
        sys.exit(f'Incomplete coverage: {len(missing)} missing tiles {sorted(missing)[:20]}')

for x, z, encoded_size in manifest['tiles']:
    tile = bundle / 't' / f'{x}_{z}.bin.gz'
    if tile.stat().st_size != encoded_size:
        sys.exit(f'Mesh size mismatch {tile.name}')
    decoded = gzip.decompress(tile.read_bytes())
    if decoded[:4] != b'MK3Q':
        sys.exit(f'Mesh format mismatch {tile.name}')
    offset = 8 + struct.unpack_from('<I', decoded, 4)[0]
    header = json.loads(decoded[8:offset])
    pad = lambda size: (size + 3) & ~3
    for layer in header['layers']:
        size = 2 if layer['i16'] else 4
        offset += pad(layer['nv'] * 6) + pad(layer['nv'] * 3) + layer['nv'] * layer['e'] * 4
        indices = memoryview(decoded)[offset:offset + layer['ni'] * size].cast('H' if size == 2 else 'I')
        if layer['ni'] % 3 or len(indices) != layer['ni'] or (indices and max(indices) >= layer['nv']):
            sys.exit(f'Invalid mesh indices {tile.name}')
        offset += pad(layer['ni'] * size)
    if offset != len(decoded):
        sys.exit(f'Invalid mesh layout {tile.name}')
for key in manifest['net']:
    with gzip.open(bundle / 'n' / f'{key}.json.gz', 'rt') as f:
        for road in json.load(f)['roads']:
            n = len(road['h'])
            if n < 2 or len(road['p']) != 2 * n or ('wp' in road and len(road['wp']) != n):
                sys.exit(f'Invalid road profile in {key}')

release = hashlib.sha256(f'{map_sha}/{app_sha}'.encode()).hexdigest()
prefix = f'/releases/{release}/'
html = (app / 'v3/index.html').read_text()
for needle in ("const DEVELOPMENT_RELEASE='';", "const DEVELOPMENT_MAP='';", '<head>'):
    if html.count(needle) != 1:
        sys.exit(f'Missing release placeholder {needle}')
html = html.replace('<head>', f'<head><base href="{prefix}app/v3/">')
html = html.replace("const DEVELOPMENT_RELEASE='';", f"const DEVELOPMENT_RELEASE='{release}';")
html = html.replace("const DEVELOPMENT_MAP='';", f"const DEVELOPMENT_MAP='{prefix}map/';")
release_file.write_text(release)
(app / 'v3/index.html').write_text(html)
print(f"Validated {len(manifest['tiles'])} meshes and {len(manifest['net'])} network tiles")
