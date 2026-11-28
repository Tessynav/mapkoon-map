"""(Nov 28, step 2) the City of Montréal's public tree inventory (arbres publics, CC BY 4.0): every street and park tree
the city looks after, with its trunk size. Written small, in map metres, for build.py.

  python builder/trees.py out.json.gz
"""
import sys, os, json, gzip, csv, io, math, urllib.request

LON0, LAT0 = -73.5625, 45.4575
KX = 111320 * math.cos(math.radians(LAT0)); KY = 110540
UA = 'Mozilla/5.0 (X11; Linux x86_64) MapKoon map builder'


def get(u, timeout=300):
    return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': UA}), timeout=timeout)


def find_csv():
    d = json.load(get('https://donnees.montreal.ca/api/3/action/package_show?id=arbres', 60))
    res = [r for r in d['result']['resources'] if (r.get('format') or '').lower() == 'csv' or r['url'].lower().endswith('.csv')]
    # (the full inventory, not a sample or the dictionary)
    res.sort(key=lambda r: (('public' not in (r.get('name') or '').lower() + r['url'].lower()), -(r.get('size') or 0)))
    return res[0]['url']


def main(out):
    url = find_csv(); print('trees from', url, flush=True)
    raw = get(url).read().decode('utf-8-sig', 'replace')
    rd = csv.DictReader(io.StringIO(raw))
    cols = {c.lower(): c for c in rd.fieldnames or []}
    lo, la, dh = cols.get('longitude'), cols.get('latitude'), cols.get('dhp')
    if not lo or not la: raise SystemExit('no Longitude/Latitude columns: %s' % rd.fieldnames)
    T = []
    for r in rd:
        try:
            x, y = float(r[lo]), float(r[la])
        except (TypeError, ValueError):
            continue
        if not (-74.2 < x < -73.2 and 45.2 < y < 45.9): continue
        try: d = int(float(r.get(dh) or 0))
        except ValueError: d = 0
        T.append([round((x - LON0) * KX, 1), round(-(y - LAT0) * KY, 1), min(d, 150)])
    with gzip.open(out, 'wt') as fo: json.dump({'t': T, 'credit': 'Ville de Montréal, arbres publics (CC BY 4.0)'}, fo, separators=(',', ':'))
    print('trees', len(T), 'written', out, os.path.getsize(out) // 1024, 'KB', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
