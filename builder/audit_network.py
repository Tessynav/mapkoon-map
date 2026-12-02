"""Read-only audit of generated network tiles against original Overture lines.
Usage: python builder/audit_network.py DATA SITE REPORT.json
DATA contains segment.json and optionally city.json.gz from the same build.
Municipal coverage is a diagnostic, not proof of error (coverage can be incomplete).
No tiles or source data are modified.
"""
import argparse
import gzip
import json
import math
from pathlib import Path
from shapely import wkb
from shapely.geometry import LineString, Point
from shapely.ops import transform
import city

def metrics(points, source, heights, surface=None, step=5):
    line = LineString(points)
    n = max(1, math.ceil(line.length / step))
    samples = [line.interpolate(line.length * i / n) for i in range(n + 1)]
    ds = sorted(source.distance(p) for p in samples) if source is not None else []
    grades = [abs(b-a)/d for a,b,p,q in zip(heights,heights[1:],points,points[1:])
              if (d := math.dist(p,q)) > 0.01]
    return {
        'length_m': round(line.length, 2),
        'source_max_m': round(max(ds), 3) if ds else None,
        'source_p95_m': round(ds[math.ceil(.95*len(ds))-1], 3) if ds else None,
        'max_grade': round(max(grades), 4) if grades else None,
        'municipal_centerline_inside_fraction': (
            round(sum(surface.covers(p) for p in samples)/len(samples), 4)
            if surface is not None else None)
    }

def audit(data, site, municipal=None):
    sources = {}
    for r in json.loads((data/'segment.json').read_text()):
        if r.get('subtype') != 'road': continue
        g = wkb.loads(bytes.fromhex(r['geometry']))
        if g.geom_type != 'LineString': continue
        sources[r['id']] = transform(lambda x,y,z=None: ((x-city.LON0)*city.KX, -(y-city.LAT0)*city.KY), g)
    seen = {}
    conflicts = set()
    for f in sorted((site/'n').glob('*.json.gz')):
        with gzip.open(f,'rt') as fp: rows = json.load(fp)['roads']
        for r in rows:
            key = r['g']
            if key in seen and seen[key] != r: conflicts.add(key)
            else: seen[key] = r
    if not seen: raise ValueError('No network roads found')
    rows = []
    for key,r in seen.items():
        p = r['p']; h = r['h']
        if len(p)<4 or len(p)%2 or len(h)!=len(p)//2 or not all(math.isfinite(v) for v in p+h):
            rows.append({'id':key,'flags':['invalid_geometry']}); continue
        pts = list(zip(p[::2],p[1::2]))
        source = sources.get(key.split('~')[0])
        # Municipal checks are restricted to ground-level roads; absent coverage remains unknown.
        surface = None
        if max(h)<=.15 and (data/'city.json.gz').exists():
            # Load once for the complete input area, not once per road.
            surface = municipal if municipal is not None and municipal.intersects(LineString(pts).buffer(15)) else None
        m = metrics(pts,source,h,surface)
        m['municipal_reference'] = 'nearby_partial_or_full' if surface is not None else 'unverified'
        m['class'] = r.get('c')
        m['location'] = [round(city.LON0 + pts[len(pts)//2][0]/city.KX, 6), round(city.LAT0 - pts[len(pts)//2][1]/city.KY, 6)]
        flags = []
        if source is None: flags.append('source_unavailable')
        elif m['source_max_m']>1: flags.append('source_deviation_gt_1m')
        if m['max_grade'] is not None and m['max_grade']>.12: flags.append('grade_gt_12pct')
        if m['municipal_centerline_inside_fraction'] is not None and m['municipal_centerline_inside_fraction']<.95:
            flags.append('municipal_coverage_or_alignment_review')
        if key in conflicts: flags.append('cross_tile_conflict')
        rows.append(dict(id=key,flags=flags,**m))
    from collections import Counter
    return {'roads':len(rows),'flag_counts':dict(Counter(f for r in rows for f in r['flags'])), 'results':rows}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('data','site','report'): ap.add_argument(name,type=Path)
    a=ap.parse_args()
    municipal=city.load(str(a.data/'city.json.gz'))
    report=audit(a.data,a.site,municipal)
    a.report.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2))

if __name__=='__main__': main()
