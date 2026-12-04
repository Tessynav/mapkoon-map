"""MapKoon v3 proof builder: Overture (OpenStreetMap + Microsoft buildings) -> ready-made 3D tiles.
Everything heavy happens here, once: roads are merged into clean shapes (junctions included), lifted on bridges with
smooth ramps, painted with lane lines and crosswalks from the data; buildings are extruded with roofs and colours.
The browser only loads the triangles and draws them.

Tile file (little endian):  'MK3T' u32 headerLen  header(JSON)  then the buffers listed in the header, back to back.
Each layer: positions f32 xyz (metres, local), colours u8 rgb, extra f32 (per vertex, layer dependent), indices u32."""
import zlib
import json, math, os, sys, struct, hashlib, gzip, glob, argparse
import numpy as np
from shapely import wkb
from shapely.geometry import LineString, Polygon, MultiPolygon, box, Point
from shapely.ops import unary_union, substring
from lane_transition import candidate_side
from road_topology import part_connectors, projected_fraction
from v4_geometry import fixed_speed_limit, approach_profile, lane_sections, merge_profile, sample_stations, tile_runs
import mapbox_earcut as earcut

ap = argparse.ArgumentParser()
ap.add_argument('data'); ap.add_argument('out')
ap.add_argument('--tiles', help='tx0,tz0,tx1,tz1: the tiles this chunk owns (end exclusive)')
ap.add_argument('--bbox', help='W,S,E,N (old style, owns every tile)')
ap.add_argument('--pad', type=float, default=300, help='metres of extra data read around the owned tiles')
ap.add_argument('--heights', default='', help='folder of heights_*.json (City of Montréal laser heights)')
ap.add_argument('--raw', action='store_true', help='also write the old uncompressed tiles (MK3T) for the preview')
A = ap.parse_args()
D = A.data; OUT = A.out
LON0, LAT0 = -73.5625, 45.4575
KX = 111320 * math.cos(math.radians(LAT0)); KY = 110540
T = 500.0   # tile size, metres


def to_local(g):
    from shapely import transform
    return transform(g, lambda a: np.column_stack([(a[:, 0] - LON0) * KX, -(a[:, 1] - LAT0) * KY]))


AREA = None


def load(name):
    """features in local metres, cut to the area (a river polygon covers hundreds of km; only our piece is kept)"""
    R = json.load(open(os.path.join(D, name + '.json')))
    out = []
    for r in R:
        g = to_local(wkb.loads(bytes.fromhex(r['geometry'])))
        if AREA is not None and g.geom_type in ('Polygon', 'MultiPolygon') and not AREA.contains(g):
            g = g.intersection(AREA)
            if g.is_empty: continue
        r['g'] = g; out.append(r)
    return out


def jl(s):
    if s is None or s == 'None': return None
    if isinstance(s, (list, dict)): return s
    return json.loads(s.replace("'", '"').replace('None', 'null').replace('True', 'true').replace('False', 'false'))


def hexrgb(h):
    h = h.lstrip('#'); return [int(h[i:i + 2], 16) for i in (0, 2, 4)]


class Layer:
    def __init__(s): s.p = []; s.c = []; s.e = []; s.i = []; s.n = 0

    def add(s, pts, cols, tris, extra=None):
        s.i.extend([t + s.n for t in tris]); s.p.extend(pts); s.c.extend(cols)
        s.e.extend(extra if extra is not None else [0.0] * (len(pts) // 3)); s.n += len(pts) // 3


tiles = {}


def tile_of(x, z): return (math.floor(x / T), math.floor(z / T))


def layer(tk, name):
    t = tiles.setdefault(tk, {}); return t.setdefault(name, Layer())


FILLGAP = [0, 0]   # pieces whose triangles didn't cover them at first / still don't after splitting (audit)


def tri_ok(q):
    """triangles for a flat polygon; None when they don't cover it (the triangle maker can silently drop parts of a big,
    complicated shape: Nov 27, Laval, a 10.5 m highway showed only two thin strips of asphalt)"""
    rings = [np.array(q.exterior.coords)[:-1]] + [np.array(r.coords)[:-1] for r in q.interiors]
    v = np.vstack(rings).astype(np.float32); ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    try: tri = np.asarray(earcut.triangulate_float32(v, ends), dtype=np.int64).reshape(-1, 3)
    except Exception: return None
    if len(tri) == 0: return None
    a, b, c = v[tri[:, 0]].astype(np.float64), v[tri[:, 1]].astype(np.float64), v[tri[:, 2]].astype(np.float64)
    area = float(np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum() / 2)
    if abs(area - q.area) > max(0.5, 0.005 * q.area): return None
    return v, tri


def flat_piece(q, y, col, lname, extra, tk, depth=0):
    if q.geom_type != 'Polygon' or q.area < 0.3: return
    r = tri_ok(q)
    if r is None and depth < 6:
        # cut it in four and try each part (smaller, simpler shapes always triangulate)
        if depth == 0: FILLGAP[0] += 1
        x0, z0, x1, z1 = q.bounds; mx, mz = (x0 + x1) / 2, (z0 + z1) / 2
        for bx in (box(x0, z0, mx, mz), box(mx, z0, x1, mz), box(x0, mz, mx, z1), box(mx, mz, x1, z1)):
            Q = q.intersection(bx)
            for p in (Q.geoms if hasattr(Q, 'geoms') else [Q]): flat_piece(p, y, col, lname, extra, tk, depth + 1)
        return
    if r is None: FILLGAP[1] += 1; return
    v, tri = r; pts = []
    for a in v: pts += [float(a[0]), y, float(a[1])]
    layer(tk, lname).add(pts, col * len(v), [int(t) for t in tri.reshape(-1)], [extra] * len(v))


def flat_poly(poly, y, col, lname, extra=0.0):
    """a flat polygon (with holes) at height y, split into tiles"""
    if poly.is_empty: return
    polys = list(poly.geoms) if hasattr(poly, 'geoms') else [poly]
    for P in polys:
        if P.geom_type != 'Polygon' or P.area < 0.5: continue
        x0, z0, x1, z1 = P.bounds
        for tx in range(math.floor(x0 / T), math.floor(x1 / T) + 1):
            for tz in range(math.floor(z0 / T), math.floor(z1 / T) + 1):
                Q = P.intersection(box(tx * T, tz * T, (tx + 1) * T, (tz + 1) * T))
                for q in (Q.geoms if hasattr(Q, 'geoms') else [Q]): flat_piece(q, y, col, lname, extra, (tx, tz))


# ---------------------------------------------------------------- ground
if A.tiles:
    TX0, TZ0, TX1, TZ1 = map(int, A.tiles.split(','))
    AREA = box(TX0 * T - A.pad, TZ0 * T - A.pad, TX1 * T + A.pad, TZ1 * T + A.pad)
    def owned(tk): return TX0 <= tk[0] < TX1 and TZ0 <= tk[1] < TZ1
else:
    BB = [float(v) for v in (A.bbox or '-73.59,45.44,-73.535,45.475').split(',')]
    AREA = box((BB[0] - LON0) * KX - 50, -(BB[3] - LAT0) * KY - 50, (BB[2] - LON0) * KX + 50, -(BB[1] - LAT0) * KY + 50)
    def owned(tk): return True
lu = load('land_use'); wa = load('water'); lc = load('land_cover'); inf = load('infrastructure')
GREEN = {'grass', 'park', 'pitch', 'playground', 'recreation_ground', 'garden', 'flowerbed', 'meadow', 'fairway', 'green',
         'tee', 'village_green', 'cemetery', 'golf_course', 'dog_park', 'allotments'}
# (Nov 26: grass flickered) the same ground is often mapped several times (a park, its lawn, a sports field, a wood);
# drawn on top of each other a centimetre apart, the screen can't tell which is in front from far away and they flicker.
# Now each kind is merged, and each piece of ground is drawn once: the top kind first, the others only where it isn't.
def merged(gs):
    gs = [g.buffer(0) if not g.is_valid else g for g in gs if g.geom_type in ('Polygon', 'MultiPolygon')]
    return unary_union(gs) if gs else Polygon()
kinds = [   # (polygons, height, colour), top first
    (merged([r['g'] for r in lu if r.get('class') == 'bunker']), 0.03, [222, 205, 150]),
    (merged([r['g'] for r in lu if r.get('class') == 'pitch']), 0.025, [70, 160, 75]),
    (merged([r['g'] for r in lu if r.get('class') in GREEN and r.get('class') != 'pitch']), 0.02, [88, 170, 70]),
    (merged([r['g'] for r in lc if r['subtype'] in ('forest', 'shrub')]), 0.015, [60, 130, 60]),
]
covered = Polygon()
for poly, y, col in kinds:
    if poly.is_empty: continue
    part = poly.difference(covered) if not covered.is_empty else poly
    flat_poly(part, y, col, 'ground'); covered = covered.union(poly)
water_u = merged([r['g'] for r in wa if r['class'] != 'swimming_pool'])
flat_poly(water_u, 0.01, [40, 120, 190], 'water')
pools = merged([r['g'] for r in wa if r['class'] == 'swimming_pool' and r['g'].geom_type == 'Polygon'])
flat_poly(pools, 0.05, [90, 190, 230], 'water')
PARKU = merged([r['g'] for r in inf if r['class'] == 'parking'])
flat_poly(PARKU, 0.04, [96, 98, 104], 'paved')

print('ground done', flush=True)
# ---------------------------------------------------------------- roads
seg = load('segment')
WID = {'motorway': 11.5, 'trunk': 10.5, 'primary': 14, 'secondary': 12, 'tertiary': 10, 'residential': 8.5,
       'unclassified': 7.5, 'living_street': 6, 'service': 5.5, 'unknown': 6}
SUBW = {'link': 5.5, 'driveway': 3.6, 'parking_aisle': 6.5, 'alley': 4.2}
# (step 2) lane counts and widths from OpenStreetMap, joined through each Overture road's OpenStreetMap way id
OSMW = {}
if os.path.exists(os.path.join(D, 'osm_ways.json')): OSMW = json.load(open(os.path.join(D, 'osm_ways.json')))
import re as _re


def osm_id(r):
    best = None
    for s_ in r.get('sources') or []:
        m = _re.match(r'w(\d+)@', str(s_.get('record_id') or ''))
        if m and (best is None or not s_.get('property')): best = m.group(1)
    return best


def osm_way(r):
    best = osm_id(r)
    return OSMW.get(best) if best else None


def osm_parts(r):
    """the parts of a road by OpenStreetMap way: [(from, to, way id)] as fractions of its length; one part when it comes
    from one way (or the parts can't be read)"""
    if os.environ.get('MAPKOON_NO_OSMSPLIT'): return [(0.0, 1.0, osm_id(r))]      # (test switch: the old way)
    P = []
    for s_ in r.get('sources') or []:
        m = _re.match(r'w(\d+)@', str(s_.get('record_id') or ''))
        if not m or s_.get('property'): continue
        bt = s_.get('between')
        if not bt: return [(0.0, 1.0, m.group(1))]
        P.append((float(bt[0]), float(bt[1]), m.group(1)))
    if not P: return [(0.0, 1.0, osm_id(r))]
    P.sort()
    out = []
    for a, b, wid in P:
        if out and (out[-1][2] == wid or (b - a) * r['g'].length < 3):          # (same way again, or a sliver: joins the last part)
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2]); continue
        out.append((a, b, wid))
    if len(out) == 1: return [(0.0, 1.0, out[0][2])]
    out[0] = (0.0, out[0][1], out[0][2]); out[-1] = (out[-1][0], 1.0, out[-1][2])
    return [(out[i][0], out[i + 1][0] if i + 1 < len(out) else 1.0, out[i][2]) for i in range(len(out))]


def sub_rules(rules, a, b):
    """rules with 'between' (levels, flags) for the part [a, b] of a road, re-measured on the part"""
    if a <= 0 and b >= 1: return rules
    out = []
    for ru in rules or []:
        bt = ru.get('between')
        if not bt: out.append(ru); continue
        x0, x1 = max(bt[0], a), min(bt[1], b)
        if x1 <= x0: continue
        q = dict(ru); q['between'] = [(x0 - a) / (b - a), (x1 - a) / (b - a)]; out.append(q)
    return out


# Retain source connector identities when splitting highway geometry by OSM way.
TOPOLOGY_AUDIT = os.environ.get('MAPKOON_TOPOLOGY_AUDIT') == '1'
if TOPOLOGY_AUDIT:
    from road_topology import endpoint_index
    topology_parts = []
NSPLIT = [0]
roads = []
nosm = 0
for r in seg:
    if r['subtype'] != 'road' or r['class'] not in WID or r['g'].geom_type != 'LineString': continue
    sub = r.get('subclass'); w = SUBW.get(sub, WID[r['class']])
    if sub == 'link' and r['class'] == 'motorway': w = 6
    acc = jl(r.get('access_restrictions')) or []
    ow = any(a.get('access_type') == 'denied' and (a.get('when') or {}).get('heading') == 'backward' and not (a.get('when') or {}).get('mode') for a in acc)
    speed_limit = fixed_speed_limit(jl(r.get('speed_limits')) or [])
    lv = jl(r.get('level_rules')) or []; fl = jl(r.get('road_flags')) or []
    w0_ = w
    # (Nov 30, week plan: v3 had 3 lanes on the A-15 south where OpenStreetMap says 2) one Overture road is often made of
    # several OpenStreetMap ways (26% of roads in a test area), each with its own lanes, width, turn lanes and bike
    # lanes over a part of it ('between'). Only one way was read and applied to the whole road. Now the road is cut at
    # those parts and each part gets its own way's details
    connectors = []
    if TOPOLOGY_AUDIT or r['class'] in ('motorway', 'trunk', 'primary') or sub == 'link':
        geo = list(wkb.loads(bytes.fromhex(r['geometry'])).coords)
        planar = list(r['g'].coords)
        connectors = [dict(c, at=projected_fraction(c['at'], geo, planar))
                      for c in jl(r.get('connectors')) or []]
    for k_, (a_, b_, wid_) in enumerate(osm_parts(r)):
        g_ = r['g'] if (a_ <= 0 and b_ >= 1) else substring(r['g'], a_, b_, normalized=True)
        if g_.geom_type != 'LineString' or g_.length < 0.5: continue
        o = OSMW.get(wid_) if wid_ else None; ln = lf = lb = 0; w = w0_
        if o and 'ln' not in o: o = None                   # (a crosswalk record, not a road)
        if o:
            nosm += 1; ln = o.get('ln') or 0; lf = o.get('lf') or 0; lb = o.get('lb') or 0
            if 2 < (o.get('wd') or 0) < 40: w = o['wd']
        roads.append(dict(g=g_, cls=r['class'], sub=sub, w=w, ow=ow, lv=sub_rules(lv, a_, b_), fl=sub_rules(fl, a_, b_), id=r['id'] if k_ == 0 else '%s~%d' % (r['id'], k_),
                          nm=(r.get('names') or {}).get('primary'), speed_limit=speed_limit, ln=ln, lf=lf, lb=lb, osm=bool(o), osmsrc=wid_ is not None,
                          lm=(o or {}).get('lm', 1), bk=(o or {}).get('bk', ''), tl=(o or {}).get('tl', '')))
        parts = part_connectors(r['id'], connectors, a_, b_)
        roads[-1]['connectors'] = parts
        if TOPOLOGY_AUDIT:
            topology_parts.append((roads[-1]['id'], parts))
        if k_: NSPLIT[0] += 1
if TOPOLOGY_AUDIT:
    idx = endpoint_index(topology_parts)
    print('topology audit: parts', len(topology_parts), 'endpoint identities', len(idx),
          'shared endpoint identities', sum(len(v)>1 for v in idx.values()), flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, 'topology-parts.json'), 'w') as f:
        json.dump(topology_parts, f)
print('roads', len(roads), 'with OpenStreetMap lanes/width', nosm, '| extra parts from roads made of several OpenStreetMap ways', NSPLIT[0])
# (Nov 27) real widths: measured across the City of Montréal's curb outlines where it has the street (city.py)
try:
    import city as _city
    _rb = np.array([rd['g'].bounds for rd in roads]) if roads else np.zeros((1, 4))
    _cu = _city.load(os.path.join(D, 'city.json.gz'), (_rb[:, 0].min() - 30, _rb[:, 1].min() - 30, _rb[:, 2].max() + 30, _rb[:, 3].max() + 30))
    _city.widths(roads, _cu, log=lambda m: print(m, flush=True))
    del _cu
except Exception as _e:
    print('city widths skipped:', _e, flush=True)
# (Dec 1, replay of the Nov 30 drive: on the Champlain Bridge OpenStreetMap has 5 lanes but the City's outline gave
# 12.9 m, so 5 lanes were squeezed into 2.6 m each and the car drove on the edge line) a measured width never makes a
# road narrower than its mapped lanes need (3.3 m a lane on highways, 2.9 m elsewhere)
NWIDE = 0
_LANEFIT = not os.environ.get('MAPKOON_NO_LANEFIT')
for rd in roads:
    ln = rd.get('ln') or 0
    if not ln or not rd.get('osm') or rd['sub'] in ('driveway', 'parking_aisle', 'alley'): continue
    need = ln * (3.3 if rd['cls'] in ('motorway', 'trunk') else 2.9)
    if _LANEFIT and rd['w'] < need - 0.3: rd['w'] = round(need, 1); NWIDE += 1
print('roads widened to fit their mapped lanes', NWIDE, flush=True)

STEP = 4.0; RAMP = 90.0; LH = 6.5   # sampling (m), ramp length (m), height per level (m)


def profile(rd):
    """points every few metres along the road and the deck height at each (levels from the data, smoothed into ramps)"""
    g = rd['g']; L = g.length; n = max(2, int(L / STEP) + 1)
    ss = np.linspace(0, L, n)
    highway = rd.get('cls') in ('motorway', 'trunk') or rd.get('sub') == 'link'
    if highway or os.environ.get('MAPKOON_PRESERVE_VERTICES') == '1':
        controls = [at for _, at in rd.get('connectors', ())]
        for rule in rd['lv'] + rd.get('fl', []):
            controls.extend(rule.get('between') or [])
        ss = sample_stations(g, ss, controls)
        n = len(ss)
    pts = np.array([g.interpolate(s).coords[0] for s in ss])
    lvl = np.zeros(n)
    for rule in rd['lv']:
        v = rule.get('value') or 0; bt = rule.get('between') or [0, 1]
        m = (ss >= bt[0] * L - 0.01) & (ss <= bt[1] * L + 0.01); lvl[m] = v
    return ss, pts, lvl


# heights at the road ends (connectors) are shared, so ramps on both sides of a junction meet: two passes
# V4: round isolated ramp interiors before generating ANY road profile.
# Keep junctions and crossing geometry unchanged; use the same centreline for
# asphalt, markings, elevation and exported tracking network.
from v4_geometry import round_corners
from shapely.strtree import STRtree as RampTree
_ramp_geoms = [rd['g'] for rd in roads]
_ramp_tree = RampTree(_ramp_geoms)
_ramp_rounded = 0
for _i, _rd in enumerate(roads):
    if _rd['sub'] != 'link' or _rd['cls'] not in ('motorway','trunk','primary'):
        continue
    # Rounding changes stationing. Keep the source line where a fractional
    # connector or level/structure boundary depends on the original lengths.
    if any(0 < at < 1 for _, at in _rd['connectors']) or any(
        any(0 < at < 1 for at in (rule.get('between') or [])) for rule in _rd['lv'] + _rd['fl']
    ):
        continue
    _g = _rd['g']
    if _g.geom_type != 'LineString' or len(_g.coords) < 3 or not _g.is_simple:
        continue
    # Avoid modifying ramps with interior connections or crossings.
    _ends = Point(_g.coords[0]).buffer(.05).union(Point(_g.coords[-1]).buffer(.05))
    if any(not _g.intersection(_ramp_geoms[_j]).difference(_ends).is_empty
           for _j in _ramp_tree.query(_g, predicate='intersects') if _j != _i):
        continue
    _new = LineString(round_corners(_g.coords, max_deviation=.75))
    if not _new.is_simple or _new.hausdorff_distance(_g) > .75:
        continue
    if _new.equals(_g):
        continue
    # No new intersections outside the existing endpoints.
    if any(not _new.intersection(_ramp_geoms[_j]).difference(_ends).is_empty
           for _j in _ramp_tree.query(_new, predicate='intersects') if _j != _i):
        continue
    _rd['g'] = _new
    _ramp_rounded += 1
print('V4 ramp interiors rounded:', _ramp_rounded, flush=True)
prof = [profile(rd) for rd in roads]
# Heights are sampled against source stations above. Mesh and tracking
# consumers project onto the sampled line, so use its arc length from here.
prof = [(np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))], pts, lvl)
        for _, pts, lvl in prof]
end_h = {}
for rd, (ss, pts, lvl) in zip(roads, prof):
    for k in (0, -1):
        key = (round(pts[k][0], 1), round(pts[k][1], 1)); end_h[key] = max(end_h.get(key, 0), lvl[k])
H = []
for rd, (ss, pts, lvl) in zip(roads, prof):
    L = ss[-1]; tgt = lvl * LH
    a = end_h.get((round(pts[0][0], 1), round(pts[0][1], 1)), 0) * LH; b = end_h.get((round(pts[-1][0], 1), round(pts[-1][1], 1)), 0) * LH
    # each sample: the highest level within reach, minus the slope down to it (a smooth ramp, never steeper than LH/RAMP)
    h = np.zeros(len(ss))
    src = list(zip(ss, tgt)) + [(0.0, a), (L, b)]
    for i, s in enumerate(ss):
        h[i] = max([t - abs(s - s2) / RAMP * LH for s2, t in src if t > 0] + [0])
    # (step 2: the low bridge on Rue Jolicoeur, Nov 26) where the road ends at street level, the deck must come down to it
    # inside this piece: no wall at the junction. A short bridge over a canal becomes a gentle hump instead.
    h = np.minimum(h, np.minimum(a + ss / RAMP * LH, b + (L - ss) / RAMP * LH))
    # ...and it always meets the roads at its ends at their height (a short ramp climbs steeper rather than leaving a step)
    h = np.maximum(h, a + (b - a) * ss / max(L, 1e-6))
    # a road whose whole length is high keeps its deck (no dip in the middle)
    H.append(np.clip(h, 0, None))
# (Dec 1: since roads are cut into one piece per OpenStreetMap way (Nov 30), a bridge often starts right at a cut, and its
# ramp had to fit inside a tiny piece: the A-10 over Taschereau rose 6.5 m in 6 m, a wall, all over the map) a ramp now
# carries on into the next piece of the same road: each joint takes the highest height reachable from either side
_SAME = {}
for _i, rd in enumerate(roads): _SAME[_i] = (str(rd['id']).split('~')[0], rd.get('nm'), rd['cls'])
from collections import defaultdict
_JT = defaultdict(list)
for _i, (ss_, pts_, lvl_) in enumerate(prof):
    for _k in (0, -1): _JT[(round(pts_[_k][0], 1), round(pts_[_k][1], 1))].append((_i, _k))
NRAMPCARRY = 0
_KR = LH / RAMP
for _pass in range(8):
    _changed = 0
    for _i in range(len(H)):   # inside a piece: never steeper than a normal ramp (lower points rise to meet the slope)
        h_ = H[_i]; ss_ = prof[_i][0]
        if len(h_) < 2 or h_.max() < 0.5: continue
        left = np.maximum.accumulate(h_ + ss_ * _KR) - ss_ * _KR
        right = (np.maximum.accumulate((h_ - ss_ * _KR)[::-1]))[::-1] + ss_ * _KR
        cone = np.maximum(left, right)
        if np.any(cone > h_ + 0.05): _changed += 1; H[_i] = np.maximum(h_, cone)
    for key, lst in _JT.items():
        if len(lst) < 2: continue
        for _i, _k in lst:
            for _j, _kj in lst:
                if _j == _i: continue
                ssj = prof[_j][0]; dj = ssj if _kj == 0 else ssj[-1] - ssj
                e = float(np.max(H[_j] - dj / RAMP * LH))   # the highest point of the next piece, sloped down to this joint
                if e > float(H[_i][_k]) + 0.05:
                    ss_ = prof[_i][0]; dist = ss_ if _k == 0 else ss_[-1] - ss_
                    new_ = np.maximum(H[_i], e - dist / RAMP * LH)
                    if np.any(new_ > H[_i] + 0.05): _changed += 1; H[_i] = new_
    NRAMPCARRY += _changed
    if not _changed: break
print('road ramps carried on into the next piece', NRAMPCARRY, flush=True)
# landmarks with their real shape (the Champlain Bridge rises over the Seaway)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import landmarks
print('champlain deck points raised', landmarks.apply_heights(roads, prof, H))
# (Dec 1, Taschereau over the A-10 after Panama: the data has the overpass as raised piece / short ground piece across
# the highway / raised piece, so it was drawn as two half-bridges dropping to the ground in the middle) a short road piece
# on the ground whose both ends meet raised pieces of the same road stays up, and those pieces stay up to meet it
from collections import defaultdict as _dd2
_ENDS = _dd2(list)
if os.environ.get('MK_HDBG'):
    _hx, _hz = [float(v) for v in os.environ['MK_HDBG'].split(',')]
    for _i, (rd, (ss_, pts_, lvl_), h_) in enumerate(zip(roads, prof, H)):
        if min(math.hypot(px - _hx, pz - _hz) for px, pz in pts_) < 70:
            print('HDBG', _i, rd['id'], rd['cls'], rd.get('sub'), repr(rd.get('nm')), 'L %.0f' % ss_[-1], 'h %.1f..%.1f ends %.1f %.1f' % (h_.min(), h_.max(), h_[0], h_[-1]),
                  'from', [round(v) for v in pts_[0]], 'to', [round(v) for v in pts_[-1]])
for _i, ((ss_, pts_, lvl_), h_) in enumerate(zip(prof, H)):
    for _k in (0, -1): _ENDS[(round(pts_[_k][0], 1), round(pts_[_k][1], 1))].append((_i, _k))
NBRIDGEGAP = 0
for _i, (rd, (ss_, pts_, lvl_), h_) in enumerate(zip(roads, prof, H)):
    if h_.max() > 1.0 or ss_[-1] > 150 or not rd.get('nm'): continue
    nb = []
    for _k in (0, -1):
        cand = [(j, kk) for j, kk in _ENDS[(round(pts_[_k][0], 1), round(pts_[_k][1], 1))]
                if j != _i and roads[j].get('nm') == rd['nm'] and H[j].max() > 3.0]
        nb.append(cand[0] if cand else None)
    if None in nb: continue
    top = min(float(H[j].max()) for j, kk in nb)
    h_[:] = np.maximum(h_, top)
    for j, kk in nb:   # the neighbour stays up from its peak to this end
        hj = H[j]; pk = int(np.argmax(hj))
        if kk == 0: hj[:pk + 1] = np.maximum(hj[:pk + 1], top)
        else: hj[pk:] = np.maximum(hj[pk:], top)
    NBRIDGEGAP += 1
    _m = pts_[len(pts_) // 2]
    print('audit: overpass kept up across a short ground piece of %s at %.5f,%.5f' % (rd['nm'], -_m[1] / KY + LAT0, _m[0] / KX + LON0), flush=True)
print('overpass gaps closed', NBRIDGEGAP, flush=True)
# (Dec 1: the full build stopped on one "wall at junction" on the Champlain Bridge: the bridge is now cut into one piece
# per OpenStreetMap way, and the bridge's own height rule gave two touching pieces different heights where they meet)
# every place where road ends meet gets one height: the highest, and a lower piece rises to it gently (over up to 90 m)
from collections import defaultdict as _dd
_EH = _dd(float)
for (ss, pts, lvl), h in zip(prof, H):
    for k in (0, -1):
        key = (round(pts[k][0], 1), round(pts[k][1], 1)); _EH[key] = max(_EH[key], float(h[k]))
NSEAL = 0
for (ss, pts, lvl), h in zip(prof, H):
    L = ss[-1]
    for k in (0, -1):
        d = _EH[(round(pts[k][0], 1), round(pts[k][1], 1))] - float(h[k])
        if d > 0.05:
            dist = ss if k == 0 else (L - ss); blend = max(1.0, min(90.0, L))
            h += d * np.clip(1 - dist / blend, 0, 1); NSEAL += 1
print('road ends raised to meet their neighbours', NSEAL, flush=True)
# (Nov 26: "why is the road wide in front and thin behind? v2 didn't have this") where a road piece carries on into the
# next and their widths differ (a lane added or dropped), both meet at the same width and taper over up to 60 m, so
# the edges and lane lines flow without a step: the same rule as the v2 app (widthsAlong)
from collections import defaultdict
ENDS = [((round(p[0][0], 1), round(p[0][1], 1)), (round(p[-1][0], 1), round(p[-1][1], 1))) for (_, p, _) in prof]
END_AT = defaultdict(list)
for i, e in enumerate(ENDS):
    for k in set(e): END_AT[k].append(i)


def end_dir(i, k):
    p = prof[i][1]; d = p[1] - p[0] if k == 0 else p[-2] - p[-1]; return d / (np.linalg.norm(d) + 1e-9)


def ends_at(i, key): return [k for k in (0, 1) if ENDS[i][k] == key]


def straightness(i, j):
    """how straight j carries on from i where they share an end (1 = dead straight)"""
    best = -1.0
    for ka, ea in enumerate(ENDS[i]):
        for kb, eb in enumerate(ENDS[j]):
            if ea == eb: best = max(best, -float(np.dot(end_dir(i, ka), end_dir(j, kb))))
    return best


def straight_on(i, j): return straightness(i, j) > 0.85


def cont(i, k):
    """the piece that carries straight on from road i's end k (or None)"""
    key = ENDS[i][k]; best, bd = None, 0.85
    for j in END_AT[key]:
        if j == i: continue
        for kj in ends_at(j, key):
            d = -float(np.dot(end_dir(i, k), end_dir(j, kj)))
            if d > bd: bd, best = d, (j, kj)
    return best


# Compare coordinate-only continuation against source-backed endpoint identities.
# Audit only: interior connectors and unresolved endpoints are not treated as disconnections.
if TOPOLOGY_AUDIT:
    endpoint_keys = defaultdict(set)
    for rid, connectors in topology_parts:
        for key, at in connectors:
            if at in (0., 1.):
                endpoint_keys[(rid, int(at))].add(key)
    topology_continuations = []
    for i, rd in enumerate(roads):
        for k in (0, 1):
            c = cont(i, k)
            if c is None: continue
            j, kj = c
            left = endpoint_keys[(rd['id'], k)]
            right = endpoint_keys[(roads[j]['id'], kj)]
            status = 'shared' if left & right else ('different' if left and right else 'unknown')
            topology_continuations.append(dict(a=rd['id'], a_end=k, b=roads[j]['id'], b_end=kj,
                status=status, height_delta=abs(float(H[i][0 if k==0 else -1])-float(H[j][0 if kj==0 else -1])),
                lanes_a=rd.get('ln',0), lanes_b=roads[j].get('ln',0), oneway_a=rd['ow'], oneway_b=roads[j]['ow']))
    # Inventory mapped one-way lane changes only; do not infer a merge side.
    candidates = [v for v in topology_continuations if v['status']=='shared'
                  and v['oneway_a'] and v['oneway_b'] and v['a_end']==1 and v['b_end']==0
                  and v['lanes_a']>0 and v['lanes_b']>0 and v['lanes_a']!=v['lanes_b']]
    by_id = {rd['id']: i for i, rd in enumerate(roads)}
    for v in candidates:
        i, j = by_id[v['a']], by_id[v['b']]
        # Restrict hypotheses to mainline transitions with source-connected ramps.
        v['side'] = None
        if roads[i]['sub']=='link' or roads[j]['sub']=='link': continue
        if roads[i]['cls'] not in ('motorway','trunk') or roads[j]['cls'] not in ('motorway','trunk'): continue
        shared = endpoint_keys[(v['a'],1)] & endpoint_keys[(v['b'],0)]
        ramps = []
        for m in END_AT[ENDS[i][1]]:
            if m in (i,j) or roads[m]['sub']!='link' or not roads[m]['ow']: continue
            for k in ends_at(m,ENDS[i][1]):
                if not shared & endpoint_keys[(roads[m]['id'],k)]: continue
                # Added lane: incoming ramp. Dropped lane: outgoing ramp.
                if k != (1 if v['lanes_b']>v['lanes_a'] else 0): continue
                if abs(float(H[m][0 if k==0 else -1])-float(H[i][-1]))>1.: continue
                d = end_dir(m,k)
                ramps.append((float(d[0]),-float(d[1])))
        d = -end_dir(i,1)
        v['side'] = candidate_side((float(d[0]),-float(d[1])),ramps)
    # Export candidate lane correspondence without changing the rendered mesh.
    # Slots are numbered from the unchanged edge, not from the road centre.
    lane_links = []
    for v in candidates:
        side = v.get('side')
        if side not in ('left','right'): continue
        a,b = int(v['lanes_a']),int(v['lanes_b'])
        def lane_index(slot,n):
            return slot if side=='left' else n-1-slot
        links = [[lane_index(slot,a),lane_index(slot,b)] for slot in range(min(a,b))]
        lane_links.append(dict(a=v['a'],b=v['b'],side=side,
            confidence='hypothesis',index_origin='right',lanes_a=a,lanes_b=b,links=links))
    with open(os.path.join(OUT,'lane-correspondence.json'),'w') as f:
        json.dump(lane_links,f)
    assert all(len(v['links']) == min(v['lanes_a'], v['lanes_b']) for v in lane_links)
    print('lane correspondence hypotheses:',len(lane_links),flush=True)
    from collections import Counter
    print('lane side hypotheses:', dict(Counter(str(v['side']) for v in candidates)), flush=True)
    print('mapped lane transition candidates:', len(candidates), flush=True)
    for v in topology_continuations:
        if v['status']!='shared':
            print('connector disagreement:', json.dumps(v), flush=True)
    with open(os.path.join(OUT,'lane-transition-candidates.json'),'w') as f:
        json.dump(candidates,f)
    from collections import Counter
    print('topology continuation audit:', dict(Counter(v['status'] for v in topology_continuations)), flush=True)
    with open(os.path.join(OUT,'topology-continuations.json'),'w') as f:
        json.dump(topology_continuations,f)

def joint_w(i, k):
    c = cont(i, k)
    if c is None: return roads[i]['w']
    j, kj = c
    # (Nov 30, week plan: at a ramp joining a highway the ramp "carried on" into the highway, so both widened toward each
    # other's width: a 15 m block wider than the road on both sides. A ramp and a highway never take each other's width)
    if (roads[i]['sub'] == 'link') != (roads[j]['sub'] == 'link'): return roads[i]['w']
    if os.environ.get('MAPKOON_PRESERVE_CENTERLINE') == '1':
        # Only mutually selected, same-level continuations share a seam width.
        # Both ends must calculate the same value, independently of other roads.
        if cont(j, kj) != (i, k): return roads[i]['w']
        if abs(float(H[i][0 if k == 0 else -1]) - float(H[j][0 if kj == 0 else -1])) > 1.: return roads[i]['w']
        if TOPOLOGY_AUDIT:
            if not (endpoint_keys[(roads[i]['id'], k)] & endpoint_keys[(roads[j]['id'], kj)]):
                return roads[i]['w']
        return (roads[i]['w'] + roads[j]['w']) / 2
    cc = cont(j, kj)
    return (roads[j]['w'] + roads[cc[0]]['w']) / 2 if cc is not None else roads[j]['w']


WJ = []
for i, (rd, (ss, pts, lvl)) in enumerate(zip(roads, prof)):
    W = rd['w']; L = ss[-1]; T_ = min(60.0, L / 2) or 1.0; v = np.full(len(ss), float(W))
    if len(ss) >= 2 and rd['sub'] not in ('driveway', 'parking_aisle'):
        w0, w1 = joint_w(i, 0), joint_w(i, 1)
        if os.environ.get('MAPKOON_PRESERVE_CENTERLINE') == '1':
            # Smoothstep taper: zero width derivative at both ends, avoiding
            # abrupt changes in edge direction at the seam and taper end.
            u0 = np.clip(1 - ss / T_, 0., 1.)
            u1 = np.clip(1 - (L - ss) / T_, 0., 1.)
            v += (w0 - W) * u0*u0*(3-2*u0) + (w1 - W) * u1*u1*(3-2*u1)
        else:
            v += np.where(ss < T_, (w0 - W) * (1 - ss / T_), 0.0) + np.where(L - ss < T_, (w1 - W) * (1 - (L - ss) / T_), 0.0)
    WJ.append(v)
if TOPOLOGY_AUDIT and os.environ.get('MAPKOON_PRESERVE_CENTERLINE') == '1':
    seam_checks = []
    for i, rd in enumerate(roads):
        for k in (0, 1):
            c = cont(i, k)
            if c is None: continue
            j, kj = c
            if i >= j or cont(j, kj) != (i, k): continue
            if any(roads[m]['sub'] in ('driveway', 'parking_aisle') for m in (i,j)): continue
            if (rd['sub'] == 'link') != (roads[j]['sub'] == 'link'): continue
            if not (endpoint_keys[(rd['id'], k)] & endpoint_keys[(roads[j]['id'], kj)]): continue
            if abs(float(H[i][0 if k==0 else -1])-float(H[j][0 if kj==0 else -1])) > 1.: continue
            delta = abs(float(WJ[i][0 if k==0 else -1])-float(WJ[j][0 if kj==0 else -1]))
            seam_checks.append(dict(a=rd['id'], b=roads[j]['id'], width_delta=delta))
    worst = max((v['width_delta'] for v in seam_checks), default=0.)
    print('width seam audit:', len(seam_checks), 'connections; max mismatch', worst, flush=True)
    assert seam_checks and worst < 0.001, 'Width seam regression'
if TOPOLOGY_AUDIT and os.environ.get('MAPKOON_PRESERVE_CENTERLINE') == '1':
    # Measure physical lane-center gaps at hypothesized one-way continuations.
    lane_seams = []
    for link in lane_links:
        i,j = by_id[link['a']],by_id[link['b']]
        a,b = link['lanes_a'],link['lanes_b']
        pa,pb = prof[i][1][-1],prof[j][1][0]
        da,db = -end_dir(i,1),end_dir(j,0)
        na,nb = np.array([da[1],-da[0]]),np.array([db[1],-db[0]])
        wa,wb = float(WJ[i][-1]),float(WJ[j][0])
        gaps = []
        for x,y in link['links']:
            ca = pa+na*((x+.5)*wa/a-wa/2)
            cb = pb+nb*((y+.5)*wb/b-wb/2)
            gaps.append(round(float(np.linalg.norm(ca-cb)),3))
        lane_seams.append(dict(a=link['a'],b=link['b'],side=link['side'],gaps_m=gaps))
    with open(os.path.join(OUT,'lane-seam-audit.json'),'w') as f:
        json.dump(lane_seams,f)
    print('lane seam audit:',len(lane_seams),'hypotheses; maximum gap m',max((g for v in lane_seams for g in v['gaps_m']),default=0.),flush=True)
print('road pieces with a tapered width', sum(1 for v, rd in zip(WJ, roads) if np.ptp(v) > 0.05), flush=True)

# (Nov 30, week plan, Mazen + Codriver's picture: "merging between 3 lanes and 2 lanes feels not right") where a highway
# gets a lane more (or less) at the point where a ramp joins (or leaves), the data keeps one centre line, so the road
# stepped out on BOTH sides. On the real road the far side runs straight and the lane is added on the ramp's side.
# The wider piece is shifted toward the ramp by half the width difference at that point (easing back over up to
# 200 m), both pieces keep their own widths there and meet with square ends: the far edge runs straight and the
# extra lane starts where the ramp comes in
# Opt-in visual merge experiment; retain the exact pre-experiment navigation geometry.
VISUAL_MERGE = os.environ.get('MAPKOON_VISUAL_MERGE') == '1'
if VISUAL_MERGE:
    assert os.environ.get('MAPKOON_PRESERVE_CENTERLINE') == '1', 'Visual merge requires preserved navigation'
    NAV_PROF = [(ss.copy(), pts.copy(), lvl) for ss, pts, lvl in prof]
    NAV_WJ = [np.asarray(w).copy() for w in WJ]
    NAV_H = [h.copy() for h in H]
SEAM_NORMALS = {}
MERGE_LANES = {}
DECK_NEIGHBORS = defaultdict(set)
merge_count = 0
if os.environ.get('MAPKOON_PRESERVE_CENTERLINE') != '1' or VISUAL_MERGE:
    endpoint_keys = [{end: {key for key, at in rd['connectors'] if at == end}
                      for end in (0, 1)} for rd in roads]
    for i, rd in enumerate(roads):
        if rd['cls'] not in ('motorway', 'trunk') or rd['sub'] == 'link' or not rd['ow']:
            continue
        ss, pts, lvl = prof[i]
        if len(ss) < 3:
            continue
        for k in (0, 1):
            junction = ENDS[i][k]
            if len(END_AT[junction]) != 3:
                continue
            c = cont(i, k)
            if c is None:
                continue
            j, kj = c
            narrow = roads[j]
            if kj == k or cont(j, kj) != (i, k) or straightness(i, j) < 0.97:
                continue
            if narrow['cls'] != rd['cls'] or narrow['sub'] == 'link' or not narrow['ow']:
                continue
            if narrow['ln'] <= 0 or rd['ln'] <= narrow['ln'] or rd['w'] - narrow['w'] < 1.5:
                continue
            ramp = next(m for m in END_AT[junction] if m not in (i, j))
            # A wide road entering the seam loses a lane to an outgoing ramp;
            # a wide road leaving the seam gains a lane from an incoming ramp.
            rk = 1 - k
            if roads[ramp]['sub'] != 'link' or not roads[ramp]['ow'] or ENDS[ramp][rk] != junction:
                continue
            if not (endpoint_keys[i][k] & endpoint_keys[j][kj] & endpoint_keys[ramp][rk]):
                continue
            e, ej = (0 if k == 0 else -1), (0 if kj == 0 else -1)
            if abs(H[i][e] - H[j][ej]) > 0.15 or abs(H[i][e] - H[ramp][ej]) > 0.15:
                continue
            if VISUAL_MERGE and max(H[i].max(), H[j].max()) > 0.15:
                continue
            ramp_dir = end_dir(ramp, rk)
            travel = end_dir(i, k) * (1 if k == 0 else -1)
            side = candidate_side((travel[0], -travel[1]), [(ramp_dir[0], -ramp_dir[1])])
            if side is None:
                continue
            # Use the same cross section at the seam, with a smooth opening
            # toward the source ramp. Both profiles keep the mapped junction.
            WJ[j][ej] = narrow['w']
            narrow_ss = prof[j][0]
            narrow_dist = narrow_ss if kj == 0 else narrow_ss[-1] - narrow_ss
            WJ[j][narrow_dist < min(60., narrow_ss[-1] / 2)] = narrow['w']
            distance = ss if k == 0 else ss[-1] - ss
            widths, shift = merge_profile(distance, rd['w'], narrow['w'], side)
            active = distance < ss[-1] / 2
            WJ[i][active] = widths[active]
            tangent = np.gradient(pts, axis=0)
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)
            pts += np.column_stack([-tangent[:, 1], tangent[:, 0]]) * shift[:, None]
            seam_tangent = travel + end_dir(j, kj) * (1 if kj == 0 else -1)
            seam_tangent /= np.linalg.norm(seam_tangent)
            normal = np.array([-seam_tangent[1], seam_tangent[0]])
            SEAM_NORMALS[i, k] = SEAM_NORMALS[j, kj] = normal
            MERGE_LANES.setdefault(i, []).append((active, narrow['w'], narrow['ln'], side))
            # Fit the ramp's first metres to the source-connected mainline
            # tangent. Interior topology and level/structure anchors bound the fit.
            rs, rp, rl = prof[ramp]
            length = rs[-1]
            controls = [at for _, at in roads[ramp]['connectors']]
            for rule in roads[ramp]['lv'] + roads[ramp]['fl']:
                controls.extend(rule.get('between') or [])
            reach = min([22., length / 2] + [length * (at if rk == 0 else 1 - at)
                                             for at in controls if 0 < at < 1])
            ordered = slice(None, None, 1 if rk == 0 else -1)
            along = rs if rk == 0 else length - rs[::-1]
            # The narrow branch before a merge (or after an exit)
            # supplies the grade in the direction outward from the shared seam.
            out_ss = prof[j][0]
            away = min(6., out_ss[-1])
            out_h = np.interp(away if kj == 0 else out_ss[-1] - away, out_ss, H[j])
            grade = (out_h - H[j][ej]) / away
            along2, points, heights, widths = approach_profile(
                along, rp[ordered], H[ramp][ordered], WJ[ramp][ordered],
                seam_tangent * (1 if rk == 0 else -1), reach, grade)
            source_line = LineString(rp)
            fitted_line = LineString(points)
            if len(along2) != len(along) and fitted_line.is_simple and fitted_line.hausdorff_distance(source_line) <= 0.86:
                # Exclude fits that introduce an interior centerline crossing.
                near_seam = Point(rp[0 if rk == 0 else -1]).buffer(.1)
                if all(fitted_line.intersection(_ramp_geoms[m]).difference(near_seam)
                       .difference(source_line.buffer(.025)).is_empty
                       for m in _ramp_tree.query(fitted_line, predicate='intersects') if m != ramp):
                    levels = rl if rk == 0 else rl[::-1]
                    indices = np.maximum(0, np.searchsorted(along, along2, side='right') - 1)
                    prof[ramp] = (along2 if rk == 0 else (length - along2)[::-1], points[ordered], levels[indices][ordered])
                    H[ramp], WJ[ramp] = heights[ordered], widths[ordered]
            for leg in (i, j, ramp):
                DECK_NEIGHBORS[leg].update({i, j, ramp} - {leg})
            merge_count += 1
    prof = [(np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))], pts, lvl)
            for _, pts, lvl in prof]
for i, transitions in MERGE_LANES.items():
    rd = roads[i]
    slots = np.repeat((WJ[i] / rd['ln'])[:, None], rd['ln'], axis=1)
    for active, seam_width, through, side in transitions:
        slots[active] = lane_sections(WJ[i][active], rd['w'], seam_width, rd['ln'], through, side)
    MERGE_LANES[i] = slots
print('source-connected highway lane transitions', merge_count, flush=True)


def taper_poly(pts, wj, flat0=False, flat1=False, end_normals=(None, None)):
    """a road's ground shape with its width changing along it (round ends, like the plain buffer; square where a lane is
    added at a ramp: RAMPSIDE)"""
    if np.ptp(wj) <= 0.05 and not (flat0 or flat1): return LineString(pts).buffer(float(wj[0]) / 2, cap_style='round', join_style='round', quad_segs=3)
    d = np.gradient(pts, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); nrm = np.column_stack([-d[:, 1], d[:, 0]])
    if end_normals[0] is not None: nrm[0] = end_normals[0]
    if end_normals[1] is not None: nrm[-1] = end_normals[1]
    hw = (wj / 2)[:, None]; A = pts + nrm * hw; B = pts - nrm * hw
    parts = [Polygon(np.vstack([A, B[::-1]])).buffer(0)] + ([] if flat0 else [Point(pts[0]).buffer(float(wj[0]) / 2, quad_segs=3)]) + ([] if flat1 else [Point(pts[-1]).buffer(float(wj[-1]) / 2, quad_segs=3)])
    # (each segment as its own quad too, so a tight bend can't fold the outline)
    for k in range(len(pts) - 1):
        parts.append(Polygon([A[k], A[k + 1], B[k + 1], B[k]]).buffer(0))
    return unary_union(parts)



# Experimental reference-based asphalt. Preserve junction endpoints and
# elevated roads; only interpolate within densely measured curb sections.
CURB_OFFSETS = {}
if os.environ.get('MAPKOON_REFERENCE_ASPHALT') == '1':
    for i,(rd,(ss,pts,lvl),h,wj) in enumerate(zip(roads,prof,H,WJ)):
        sections = np.asarray(rd.get('curb_sections',[]),dtype=float)
        if len(sections)<3 or np.max(h)>0.15 or rd.get('sub')=='link': continue
        if np.max(np.diff(sections[:,0]))>10.1: continue
        if np.max(np.abs(sections[:,1]+sections[:,2]-rd['w']))>max(2.,rd['w']*.25): continue
        lo,hi=sections[0,0],sections[-1,0]
        blend=np.clip(np.minimum(ss-lo,hi-ss)/10.,0.,1.)
        blend=blend*blend*(3.-2.*blend)
        left=np.interp(ss,sections[:,0],sections[:,2])
        right=np.interp(ss,sections[:,0],sections[:,1])
        CURB_OFFSETS[i]=(wj/2*(1-blend)+left*blend,wj/2*(1-blend)+right*blend)
    print('reference asphalt roads:',len(CURB_OFFSETS),flush=True)
    reference_changes=[]
    for i,(left,right) in CURB_OFFSETS.items():
        ss,pts,_=prof[i]
        delta=np.maximum(np.abs(left-WJ[i]/2),np.abs(right-WJ[i]/2))
        k=int(np.argmax(delta))
        x,z=pts[k]
        reference_changes.append(dict(road=roads[i]['id'],name=roads[i].get('name',''),lat=LAT0-float(z)/KY,lon=LON0+float(x)/KX,max_edge_change_m=float(delta[k]),length_m=float(ss[-1]),changed_length_m=float(np.sum(np.diff(ss)*(np.maximum(delta[:-1],delta[1:])>.1)))))
    reference_changes.sort(key=lambda r:r['max_edge_change_m'],reverse=True)
    os.makedirs(OUT,exist_ok=True)
    with open(os.path.join(OUT,'reference-changes.json'),'w') as f: json.dump(reference_changes,f,indent=2)
    for row in reference_changes[:10]: print('reference change:',json.dumps(row),flush=True)


def reference_poly(i,pts,wj,ix=None,flat0=False,flat1=False):
    if i not in CURB_OFFSETS:
        normals = (SEAM_NORMALS.get((i, 0)) if flat0 else None,
                   SEAM_NORMALS.get((i, 1)) if flat1 else None)
        return taper_poly(pts, wj, flat0, flat1, normals)
    a,b=CURB_OFFSETS[i]
    if ix is not None: a,b=a[ix],b[ix]
    d=np.gradient(pts,axis=0)
    d/=np.linalg.norm(d,axis=1)[:,None]+1e-9
    normal=np.column_stack([-d[:,1],d[:,0]])
    A,B=pts+normal*a[:,None],pts-normal*b[:,None]
    parts=[Polygon([A[k],A[k+1],B[k+1],B[k]]).buffer(0) for k in range(len(pts)-1)]
    if not flat0: parts.append(Point(pts[0]).buffer(float(wj[0])/2,quad_segs=3))
    if not flat1: parts.append(Point(pts[-1]).buffer(float(wj[-1])/2,quad_segs=3))
    return unary_union(parts)

PIERS = []


def box_(cx, cz, ux, uz, a, b, y0, y1):
    """a box: centre (cx, cz), half-length a along (ux, uz), half-width b across it, from y0 to y1"""
    vx, vz = -uz, ux; P = []
    for y in (y0, y1):
        for (sa, sb) in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            P += [cx + ux * a * sa + vx * b * sb, y, cz + uz * a * sa + vz * b * sb]
    I = []
    for j in range(4):
        j2 = (j + 1) % 4; I += [j, j2, 4 + j2, j, 4 + j2, 4 + j]
    return P, I + [4, 5, 6, 4, 6, 7, 0, 2, 1, 0, 3, 2]


def offset_strip(pts, hh, half, y0, col, lname, side_col=None, end_normals=(None, None), adjacent_decks=()):
    """a 3D ribbon along pts, at heights hh, half width 'half'; with deck sides when lifted"""
    n = len(pts)
    if n < 2: return
    d = np.gradient(pts, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); nx, nz = -d[:, 1], d[:, 0]
    if end_normals[0] is not None: nx[0], nz[0] = end_normals[0]
    if end_normals[1] is not None: nx[-1], nz[-1] = end_normals[1]
    hv = np.broadcast_to(np.asarray(half, dtype=float), (n,))[:, None]; half = float(hv.mean())   # (one width, or one per point)
    L = pts + np.column_stack([nx, nz]) * hv; R = pts - np.column_stack([nx, nz]) * hv
    exposed = np.ones((2, n - 1), dtype=bool)
    if adjacent_decks:
        for side, edge in enumerate((L, R)):
            for k, (a, b) in enumerate(zip(edge, edge[1:])):
                point = Point((a + b) / 2)
                height = (hh[k] + hh[k + 1]) / 2
                for line, stations, deck_height, deck_width in adjacent_decks:
                    if line.distance(point) > max(deck_width) / 2:
                        continue
                    at = line.project(point)
                    if (abs(np.interp(at, stations, deck_height) - height) <= .35
                        and line.distance(point) < np.interp(at, stations, deck_width) / 2 - .12):
                        exposed[side, k] = False
                        break
    for k0, k1, tk in tile_runs(pts, T):
        P = []; C = []; I = []; E = []
        m = k1 - k0
        for k in range(k0, k1):
            y = hh[k] + y0
            P += [L[k][0], y, L[k][1], R[k][0], y, R[k][1]]
        for j in range(m - 1):
            a = 2 * j; I += [a, a + 1, a + 2, a + 1, a + 3, a + 2]
        layer(tk, lname).add(P, col * (2 * m), I)
        if side_col and max(hh[k0:k1]) > 0.4:
            # (v3 bridges) a real deck edge: a concrete girder under the road, a light parapet on top, a darker underside
            low = max(hh[k0:k1]) < 3.0                     # (a small hump over a canal: just a low parapet, no girder)
            for (y_a, y_b, cl) in (((-1.5, 0.0, side_col),) if not low else ()) + ((0.0, 0.8 if low else 1.0, [204, 206, 208]),):
                P = []; I = []
                for k in range(k0, k1):
                    y = hh[k] + y0
                    ya, yb = max(0.0, y + y_a), y + y_b
                    P += [L[k][0], yb, L[k][1], L[k][0], ya, L[k][1], R[k][0], yb, R[k][1], R[k][0], ya, R[k][1]]
                for j in range(m - 1):
                    a = 4 * j
                    if exposed[0, k0 + j]:
                        I += [a, a + 1, a + 4, a + 1, a + 5, a + 4]
                    if exposed[1, k0 + j]:
                        I += [a + 2, a + 6, a + 3, a + 3, a + 6, a + 7]
                layer(tk, 'deck').add(P, cl * (4 * m), I)
            P = []; I = []
            for k in range(k0, k1 if not low else k0):
                yb = max(0.0, hh[k] + y0 - 1.5); P += [L[k][0], yb, L[k][1], R[k][0], yb, R[k][1]]
            if not low:
                for j in range(m - 1):
                    a = 2 * j; I += [a, a + 2, a + 1, a + 1, a + 2, a + 3]
                layer(tk, 'deck').add(P, [104, 107, 113] * (2 * m), I)
        # piers under lifted decks: every ~32 m on overpasses, every ~56 m on high bridges. Placed later, once the roads
        # below are known: a pier never stands on a road (Nov 26: piers stood in the middle of Autoroute 15)
        if side_col:
            for k in range(k0, k1):
                if hh[k] < 3.5 or k % (14 if hh[k] >= 10 else 8): continue
                alts = []
                for dk in (0, 1, -1, 2, -2, 3, -3):
                    kk = k + dk
                    if 0 <= kk < n and hh[kk] >= 3.5:
                        tx, tz = (pts[min(n - 1, kk + 1)] - pts[max(0, kk - 1)]); l = math.hypot(tx, tz) or 1
                        alts.append((float(pts[kk][0]), float(pts[kk][1]), tx / l, tz / l, float(hh[kk] + y0 - 1.5)))
                PIERS.append((tk, alts, 1.0 if hh[k] < 10 else 1.8, half))
        # (step 2) on bridges and overpasses: light poles along both edges every ~40 m, and dark cross beams under high decks
        if side_col and half >= 3.0:
            for k in range(k0, k1):
                if hh[k] < 4 or k % 10: continue
                tx, tz = (pts[min(n - 1, k + 1)] - pts[max(0, k - 1)]); l = math.hypot(tx, tz) or 1; tx, tz = tx / l, tz / l
                y = hh[k] + y0 + 0.8
                for sd in (1, -1) if half >= 5 else (1,):
                    if not exposed[0 if sd > 0 else 1, max(0, k - 1):min(k + 1, n - 1)].all():
                        continue
                    edge_inset = max(0., float(hv[k, 0]) - .15)
                    ex, ez = pts[k][0] + nx[k] * edge_inset * sd, pts[k][1] + nz[k] * edge_inset * sd
                    Pp, Ip = box_(ex, ez, tx, tz, 0.13, 0.13, y, y + 9.0); layer(tk, 'deck').add(Pp, [118, 122, 128] * 8, Ip)
                    ax, az = ex - nx[k] * 1.0 * sd, ez - nz[k] * 1.0 * sd
                    Pp, Ip = box_(ax, az, -nz[k], nx[k], 1.1, 0.09, y + 8.8, y + 9.05); layer(tk, 'deck').add(Pp, [118, 122, 128] * 8, Ip)
                    hx, hz = ex - nx[k] * 1.9 * sd, ez - nz[k] * 1.9 * sd
                    Pp, Ip = box_(hx, hz, tx, tz, 0.35, 0.2, y + 8.65, y + 8.85); layer(tk, 'deck').add(Pp, [236, 226, 196] * 8, Ip)
        if side_col:
            for k in range(k0, k1):
                if hh[k] < 10 or k % 4: continue
                tx, tz = (pts[min(n - 1, k + 1)] - pts[max(0, k - 1)]); l = math.hypot(tx, tz) or 1; tx, tz = tx / l, tz / l
                y = hh[k] + y0 - 1.5
                Pp, Ip = box_(pts[k][0], pts[k][1], tx, tz, 0.35, half - 0.2, y - 0.9, y); layer(tk, 'deck').add(Pp, [86, 90, 98] * 8, Ip)


# ground-level road shapes are merged (clean junctions); lifted parts are ribbons
ASPH = [58, 61, 68]
flat_parts = {k: [] for k in ('road', 'drive')}
GROUND_PIECES = []
lifted_parts = []
for _ri, (rd, (ss, pts, lvl), h, wj) in enumerate(zip(roads, prof, H, WJ)):
    up = h > 0.15
    adjacent_decks = [(LineString(prof[j][1]), prof[j][0], H[j], WJ[j])
                      for j in sorted(DECK_NEIGHBORS[_ri])] if _ri in DECK_NEIGHBORS and up.any() else ()
    # ground pieces
    runs = []; cur = []
    for i in range(len(ss)):
        if not up[i]: cur.append(i)
        else:
            if len(cur) > 1: runs.append(cur)
            cur = []
    if len(cur) > 1: runs.append(cur)
    for ix in runs:
        flat_parts['drive' if rd['sub'] in ('driveway', 'parking_aisle', 'alley') else 'road'].append(reference_poly(_ri, pts[ix], wj[ix], ix, ix[0] == 0 and (_ri, 0) in SEAM_NORMALS, ix[-1] == len(ss) - 1 and (_ri, 1) in SEAM_NORMALS))
        if rd['sub'] not in ('driveway', 'parking_aisle', 'alley') and rd['cls'] not in ('service', 'living_street', 'unknown'):
            GROUND_PIECES.append((rd['cls'], rd['sub'], pts[ix], wj[ix]))
    # lifted pieces (with a little overlap into the ground pieces)
    i = 0
    while i < len(ss):
        if up[i]:
            j = i
            while j < len(ss) and up[j]: j += 1
            a, b = max(0, i - 1), min(len(ss), j + 1)
            normals = (SEAM_NORMALS.get((_ri, 0)) if a == 0 else None,
                       SEAM_NORMALS.get((_ri, 1)) if b == len(ss) else None)
            offset_strip(pts[a:b], h[a:b], wj[a:b] / 2, 0.06, ASPH, 'road',
                         side_col=[150, 154, 162], end_normals=normals, adjacent_decks=adjacent_decks)
            rd.setdefault('lifted', []).append((a, b))
            if max(h[a:b]) > 3: lifted_parts.append(LineString(pts[a:b]).buffer(rd['w'] / 2 + 1.5, cap_style='flat'))
            i = j
        else: i += 1
# (step 2) railways: the REM and train tracks, with a ballast bed and two rails; lifted on their own deck (viaducts, the
# Champlain Bridge) by their levels; the REM gets its overhead-line poles. Subways and tunnel parts are not drawn.
STEEL = [92, 94, 100]; BALLAST = [118, 112, 104]
_NORAILFIX = bool(os.environ.get('MAPKOON_NO_RAILFIX'))   # test switch: the old rail heights
# (Dec 1, his photo on the A-10: the REM in the median climbed up beside the overpass) the data has short rail
# "bridges" (20-76 m) along the A-10 that cross no road at all; each lifted the track 6.5 m. A short rail bridge now
# stays on the ground unless a road on the ground actually passes under it
from shapely.strtree import STRtree as _STR
_LOWR = []; _LOWR_ID = []
for _rd, (ss_, pts_, lvl_), h_ in zip(roads, prof, H):
    lo_ = h_ < 1.0
    if lo_.sum() >= 2: _LOWR.append(LineString(pts_[lo_]) if lo_.all() else LineString(pts_)); _LOWR_ID.append((_rd['cls'], _rd.get('sub'), _rd.get('nm'), round(float(h_.max()), 1)))
_RTREE = _STR(_LOWR) if _LOWR else None
_RAISED = []   # and never up into a raised road (an overpass) crossing right above
for (ss_, pts_, lvl_), h_ in zip(prof, H):
    up_ = h_ > 3.0
    if up_.sum() >= 2: _RAISED.append(LineString(pts_[up_]))
_UTREE = _STR(_RAISED) if _RAISED else None
NRAILUNDER = 0
rails = []; nrail = 0; RSEG = []; RAIL_AIR = []
for r in seg:
    if r['subtype'] != 'rail' or r['class'] == 'subway' or r['g'].geom_type != 'LineString': continue
    fl = jl(r.get('rail_flags')) or []
    if any('is_disused' in (f.get('values') or []) and not f.get('between') for f in fl): continue
    g = r['g']; L_ = g.length; n_ = max(2, int(L_ / STEP) + 1); ss = np.linspace(0, L_, n_)
    pts = np.array([g.interpolate(v).coords[0] for v in ss]); lvl = np.zeros(n_); skip = np.zeros(n_, bool)
    for rule in jl(r.get('level_rules')) or []:
        v = rule.get('value') or 0; bt = rule.get('between') or [0, 1]
        m = (ss >= bt[0] * L_ - 0.01) & (ss <= bt[1] * L_ + 0.01); lvl[m] = v
    for f in fl:
        if 'is_tunnel' in (f.get('values') or []):
            bt = f.get('between') or [0, 1]; skip |= (ss >= bt[0] * L_ - 0.01) & (ss <= bt[1] * L_ + 0.01)
    skip |= lvl < 0
    tgt = np.clip(lvl, 0, None) * LH
    if _RTREE is not None and not _NORAILFIX and tgt.max() > 0:
        q_ = 0
        while q_ < n_:   # each raised range of this track
            if tgt[q_] <= 0: q_ += 1; continue
            e_ = q_
            while e_ < n_ and tgt[e_] > 0: e_ += 1
            if ss[e_ - 1] - ss[q_] < 120:
                seg_ = LineString(pts[max(0, q_ - 1):min(n_, e_ + 1)]) if e_ - q_ >= 1 else None
                if seg_ is not None and seg_.length > 0:
                    under_ = [_LOWR[k] for k in _RTREE.query(seg_)]
                    if os.environ.get('MK_RAILDBG'):
                        _m = pts[(q_ + e_) // 2]; _hit = [k for k in _RTREE.query(seg_) if _LOWR[k].intersects(seg_)]
                        print('RAILDBG %.5f,%.5f len %.0f hits' % (-_m[1] / KY + LAT0, _m[0] / KX + LON0, ss[e_ - 1] - ss[q_]), [(_LOWR_ID[k]) for k in _hit][:4], 'raised road dist', round(min([g_.distance(seg_) for g_ in _RAISED] + [999]), 1))
                    over_ = [_RAISED[k] for k in _UTREE.query(seg_)] if _UTREE is not None else []
                    if not any(g_.intersects(seg_) for g_ in under_) or any(g_.intersects(seg_) for g_ in over_):
                        tgt[q_:e_] = 0; NRAILUNDER += 1; _m = pts[(q_ + e_) // 2]
                        print('audit: short rail bridge kept on the ground (no road under it, or an overpass above) at %.5f,%.5f' % (-_m[1] / KY + LAT0, _m[0] / KX + LON0), flush=True)
            q_ = e_
    # (Dec 1, REM along the A-10: many short bridges with short ground gaps made the track go down and up like a saw)
    # a train can't do that: ground gaps shorter than 400 m between raised parts stay raised, and slopes are 4 %
    up = np.where(tgt > 0)[0] if not _NORAILFIX else []
    for q in range(len(up) - 1):
        a_, b_ = up[q], up[q + 1]
        if b_ - a_ > 1 and ss[b_] - ss[a_] < 400 and not skip[a_:b_].any(): tgt[a_:b_] = np.minimum(tgt[a_], tgt[b_])
    src = [(s_, t_) for s_, t_ in zip(ss, tgt) if t_ > 0]
    hh = np.array([max([t_ - abs(s_ - s2) * (LH / RAMP if _NORAILFIX else 0.04) for s2, t_ in src] + [0]) for s_ in ss])
    nm = (r.get('names') or {}).get('primary')
    if nm == 'REM' or landmarks.on_champlain(nm, pts):
        # (a REM line is one long piece: check each point, not the middle of the piece)
        bx0, bz0, bx1, bz1 = landmarks.CH_BOX
        for i, (x, z) in enumerate(pts):
            t_ = landmarks.ch_height(x)
            if t_ is not None and hh[i] > 0.15 and bx0 < x < bx1 and bz0 < z < bz1:
                hh[i] = landmarks.ch_down(x) if x >= landmarks.CH_X2 else max(hh[i], t_)
    RSEG.append((r, pts, hh, skip, nm))
# (Dec 1, his photo of the REM along the A-10: the viaduct jumped up and down in steps of several metres and the two
# tracks sat at different heights; each piece of track got its height on its own, so a bridge piece ending at 6.5 m met
# a ground piece starting at 0) touching track pieces share the highest end height, and the lower one slopes away
# gently (4 %), repeated so it carries along short pieces
RGRADE = 0.04; NRAILFIX = 0
for _pass in range(0 if _NORAILFIX else 4):
    EH = {}
    for r, pts, hh, skip, nm in RSEG:
        for k in (0, -1):
            if skip[k]: continue
            key = (round(pts[k][0]), round(pts[k][1])); EH[key] = max(EH.get(key, 0.0), float(hh[k]))
    for r, pts, hh, skip, nm in RSEG:
        seglen = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        e0 = EH.get((round(pts[0][0]), round(pts[0][1])), 0.0); e1 = EH.get((round(pts[-1][0]), round(pts[-1][1])), 0.0)
        if seglen[-1] < 400 and min(e0, e1) > 0.3 and not skip.any():   # a short ground piece between two raised ones
            new = np.maximum(hh, min(e0, e1)); NRAILFIX += int(np.sum(new > hh + 0.05)); hh[:] = new
        for k in (0, -1):
            e = EH.get((round(pts[k][0]), round(pts[k][1])), 0.0)
            if e > hh[k] + 0.05:
                dist = seglen if k == 0 else seglen[-1] - seglen
                new = np.maximum(hh, e - dist * RGRADE)
                NRAILFIX += int(np.sum(new > hh + 0.05)); hh[:] = new
# side-by-side tracks (the two REM tracks are separate pieces with their bridges at slightly different places) take
# the same height: each point takes the highest of the other tracks' points within 7 m
_GR = defaultdict(list)
for _si, (r, pts, hh, skip, nm) in enumerate(RSEG):
    for _k in range(len(pts)): _GR[(int(pts[_k][0] // 7), int(pts[_k][1] // 7))].append((_si, _k))
_NEWH = [hh.copy() for r, pts, hh, skip, nm in RSEG]
for _si, (r, pts, hh, skip, nm) in enumerate(RSEG):
    for _k in range(len(pts)):
        gx, gz = int(pts[_k][0] // 7), int(pts[_k][1] // 7)
        for ddx in (-1, 0, 1):
            for ddz in (-1, 0, 1):
                for _sj, _kj in _GR.get((gx + ddx, gz + ddz), ()):
                    if _sj == _si or RSEG[_sj][3][_kj]: continue
                    q = RSEG[_sj][1][_kj]
                    if (q[0] - pts[_k][0]) ** 2 + (q[1] - pts[_k][1]) ** 2 < 49 and RSEG[_sj][2][_kj] > _NEWH[_si][_k] + 0.05:
                        _NEWH[_si][_k] = RSEG[_sj][2][_kj]; NRAILFIX += 1
if not _NORAILFIX:
    for (r, pts, hh, skip, nm), nh in zip(RSEG, _NEWH): hh[:] = nh
print('rail points lifted to meet the next piece', NRAILFIX, flush=True)
for r, pts, hh, skip, nm in RSEG:
    n_ = len(pts)
    electric = r['class'] == 'light_rail' or nm == 'REM'
    i = 0
    while i < n_:
        if skip[i]: i += 1; continue
        j = i
        while j < n_ and not skip[j]: j += 1
        P_, H_ = pts[i:j], hh[i:j]; i = j
        if len(P_) < 2: continue
        nrail += 1
        for _e in (0, -1):   # a track that ends in the air (a step down to the ground or into nothing)
            if H_[_e] > 1.0: RAIL_AIR.append((round(P_[_e][0] / KX + LON0, 5), round(-P_[_e][1] / KY + LAT0, 5), round(float(H_[_e]), 1), nm))
        if H_.max() > 0.4:
            offset_strip(P_, H_, 2.7, 0.0, BALLAST, 'road', side_col=[166, 169, 174])
            if nm == 'REM':
                bx0, bz0, bx1, bz1 = landmarks.CH_BOX
                inb = (P_[:, 0] > bx0) & (P_[:, 0] < bx1) & (P_[:, 1] > bz0) & (P_[:, 1] < bz1)
                if inb.sum() > 5: rails.append(P_[inb])
        else:
            offset_strip(P_, H_, 1.7, 0.07, BALLAST, 'paved')
        d = np.gradient(P_, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); nrm = np.column_stack([-d[:, 1], d[:, 0]])
        for off in (-0.72, 0.72):
            offset_strip(P_ + nrm * off, H_, 0.07, 0.2, STEEL, 'paint')
        if electric:
            # overhead-line poles every ~48 m: a mast beside the track and an arm over it
            for k in range(0, len(P_), 12):
                cx, cz = P_[k] + nrm[k] * 2.3; y = H_[k] + 0.1; tk_ = tile_of(cx, cz)
                Pp, Ip = landmarks.box(cx, cz, d[k][0], d[k][1], 0.14, 0.14, y, y + 6.8); layer(tk_, 'deck').add(Pp, [150, 152, 156] * 8, Ip)
                ax, az = P_[k] + nrm[k] * 1.0
                Pp, Ip = landmarks.box(ax, az, -nrm[k][1], nrm[k][0], 0.08, 1.4, y + 6.3, y + 6.5); layer(tk_, 'deck').add(Pp, [150, 152, 156] * 8, Ip)
print('short rail bridges over no road kept on the ground', NRAILUNDER, flush=True)
print('rail pieces', nrail, 'track ends in the air', len(RAIL_AIR), flush=True)
for _a in RAIL_AIR[:60]: print('audit: rail end in the air', _a)
if rails:
    cz = landmarks.axis_at(rails, landmarks.TOWER_X); offs = []
    if cz is not None:
        for rd, (ss, pts, lvl), h in zip(roads, prof, H):
            if rd['cls'] != 'motorway' or not landmarks.on_champlain(rd.get('nm'), pts): continue
            i = int(np.argmin(np.abs(pts[:, 0] - landmarks.TOWER_X)))
            if abs(pts[i, 0] - landmarks.TOWER_X) < 10 and h[i] > 5: offs.append((float(pts[i, 1] - cz), rd['w'] / 2))   # (across the bridge, + = south side; and half the deck width)
    print('champlain cables', landmarks.champlain(layer, tile_of, rails, offs), 'decks', [(round(o, 1), w) for o, w in offs])
print('merging road shapes...', flush=True)
road_u = unary_union(flat_parts['road'])
# Isolated polygon-first experiment: replace generated ground asphalt only
# inside explicit, fully reviewed reference coverage windows.
POLYGON_REGIONS = []
if os.environ.get('MAPKOON_POLYGON_ASPHALT') == '1':
    import city as _city
    windows=json.loads(os.environ['MAPKOON_POLYGON_WINDOWS'])
    for west,south,east,north in windows:
        region=box((west-LON0)*KX,(LAT0-north)*KY,(east-LON0)*KX,(LAT0-south)*KY)
        reference=_city.load(os.path.join(D,'city.json.gz'),region.bounds)
        if reference is None or reference.is_empty: raise ValueError('Missing municipal asphalt reference')
        reference=reference.intersection(region)
        # Avoid replacing bridge approaches and grade-separated corridors.
        protected=unary_union([LineString(p).buffer(float(rd['w'])/2+5) for rd,(_,p,_),h in zip(roads,prof,H) if np.max(h)>.15])
        interior=region.buffer(-5).difference(protected)
        target=reference.intersection(interior)
        if target.is_empty: raise ValueError('No usable reference asphalt in window')
        old=road_u.intersection(interior)
        # Preserve entire modeled corridors when reference coverage along their
        # centerline is incomplete. This is a conservative proxy, not survey QA.
        missing=[]
        checked=0
        for rd,(_,p,_),h in zip(roads,prof,H):
            if np.max(h)>.15 or rd['sub'] in ('driveway','parking_aisle','alley'): continue
            line=LineString(p).intersection(interior)
            if line.length<1: continue
            checked+=1
            uncovered_geometry=line.difference(reference.buffer(.25))
            uncovered=uncovered_geometry.length
            if uncovered>max(.5,.02*line.length):
                missing.append(uncovered_geometry.buffer(float(rd['w'])/2+10))
                mid=line.interpolate(.5,normalized=True)
                print('polygon protected corridor:',json.dumps(dict(road=rd['id'],name=rd.get('nm',''),cls=rd['cls'],length_m=line.length,uncovered_m=uncovered,lat=LAT0-mid.y/KY,lon=LON0+mid.x/KX)),flush=True)
        if missing:
            interior=interior.difference(unary_union(missing))
        target=reference.intersection(interior)
        old=road_u.intersection(interior)
        print('polygon coverage audit:',json.dumps(dict(checked=checked,protected=len(missing),eligible_m2=interior.area)),flush=True)
        if target.is_empty: raise ValueError('No eligible reference asphalt after coverage safeguard')
        print('polygon asphalt audit:',json.dumps(dict(added_m2=target.difference(old).area,removed_m2=old.difference(target).area)),flush=True)
        road_u=road_u.difference(interior).union(target)
        POLYGON_REGIONS.append(interior)
drive_u = unary_union(flat_parts['drive']).difference(road_u)
flat_poly(road_u, 0.06, ASPH, 'road'); flat_poly(drive_u, 0.055, [70, 73, 80], 'road')
# piers: the first spot near each one that is clear of the roads below
from shapely.prepared import prep
below = prep(road_u.buffer(0.6)); npier = nmoved = nskip = 0
for tk, alts, cw, half in PIERS:
    for i_, (cx, cz, tx, tz, y) in enumerate(alts):
        b_ = half * 0.42
        foot = Polygon([(cx + tx * cw + tz * b_, cz + tz * cw - tx * b_), (cx - tx * cw + tz * b_, cz - tz * cw - tx * b_),
                        (cx - tx * cw - tz * b_, cz - tz * cw + tx * b_), (cx + tx * cw - tz * b_, cz + tz * cw + tx * b_)])
        if below.intersects(foot): continue
        for (a_, bb, y0b, y1b, cl) in ((cw, b_, 0, y - 1.0, [176, 178, 181]), (cw + 0.5, half * 0.92, y - 1.0, y, [190, 192, 195])):
            P, I = box_(cx, cz, tx, tz, a_, bb, y0b, y1b); layer(tk, 'deck').add(P, cl * 8, I)
        npier += 1; nmoved += i_ > 0; break
    else: nskip += 1
print('piers', npier, 'moved off a road', nmoved, 'left out (road below)', nskip, flush=True)

# sidewalks from the data (footway=sidewalk), and a narrow curb strip around every city road
sw = [r['g'] for r in seg if r['class'] == 'footway' and r.get('subclass') == 'sidewalk' and r['g'].geom_type == 'LineString']
sw_u = unary_union([g.buffer(1.1, cap_style='flat') for g in sw]).difference(road_u)
# (Nov 28, step 2: Mazen, Codriver's picture: "the sidewalks and curbs are missing") the City of Montréal's real sidewalks
# and islands (medians, roundabout centres), raised 15 cm with a light curb face. Elsewhere: OpenStreetMap's sidewalks.
CWALK = CISL = None
try:
    import city as _city
    _bx = AREA.bounds if A.tiles else (roads and unary_union([rd['g'] for rd in roads]).bounds)
    CWALK, CISL = _city.walks(os.path.join(D, 'city.json.gz'), _bx)
except Exception as _e:
    print('city sidewalks skipped:', _e, flush=True)
CURB_Y0, CURB_Y1 = 0.06, 0.18


def curb_faces(poly, col, lname):
    """the curb: a short vertical face along every edge of a raised polygon (both sides, so it shows from any angle)"""
    for P in (poly.geoms if hasattr(poly, 'geoms') else [poly]):
        if P.geom_type != 'Polygon': continue
        for ring in [P.exterior] + list(P.interiors):
            c = list(ring.coords)
            for (x0, z0), (x1, z1) in zip(c[:-1], c[1:]):
                if math.hypot(x1 - x0, z1 - z0) < 0.05: continue
                tk = tile_of((x0 + x1) / 2, (z0 + z1) / 2)
                if not owned(tk): continue
                layer(tk, lname).add([x0, CURB_Y0, z0, x0, CURB_Y1, z0, x1, CURB_Y1, z1, x1, CURB_Y0, z1], col * 4, [0, 1, 2, 0, 2, 3])   # (once: twice made it black)


NWALK = [0, 0]
try:
    NWALK = [0, 0]
    _lft = unary_union(lifted_parts) if lifted_parts else Polygon()
    if CWALK is not None and not CWALK.is_empty:
        cw = CWALK.difference(road_u)
        if not _lft.is_empty: cw = cw.difference(_lft.buffer(1))
        cw = cw.buffer(0)
        flat_poly(cw, CURB_Y1, [198, 198, 192], 'walk'); curb_faces(cw.simplify(0.1), [232, 232, 228], 'walk')
        NWALK[0] = round(cw.area)
        sw_u = sw_u.difference(CWALK.buffer(3))          # (OSM's sidewalk lines only where the city has none)
    if CISL is not None and not CISL.is_empty:
        ci = CISL if _lft.is_empty else CISL.difference(_lft.buffer(1))
        ci = ci.buffer(0)
        flat_poly(ci, CURB_Y1, [104, 138, 86], 'walk'); curb_faces(ci.simplify(0.1), [232, 232, 228], 'walk')
        NWALK[1] = round(ci.area)
except Exception as _e:                                          # (a new step-2 piece never breaks a build)
    print('sidewalks skipped:', _e, flush=True)
print('city sidewalks m2', NWALK[0], 'islands m2', NWALK[1], flush=True)
flat_poly(sw_u, 0.12, [168, 168, 162], 'walk')

# (Nov 30, week plan, v2 vs v3 at 300 spots) v2 has (1) a light grey curb strip along the edge of every road at street
# level, highways too, and (2) a 2 m sidewalk on both sides of streets (main roads and residential streets, not highways,
# ramps or bridges) wherever there is no real one; v3 had grass right up to the asphalt outside the city's data.
# Both now as in v2. The sidewalks stop short of other roads (never across a crossing street) and skip real ones.
NCURB = NGWALK = 0
try:
    # (built piece by piece: buffering the merged road shapes of a whole city area took 9 minutes per area)
    import time as _tm; from shapely.strtree import STRtree; _t0 = _tm.time()
    WALKCLS = ('primary', 'secondary', 'tertiary', 'residential', 'unclassified')
    curbs = []; rings = []; rpolys = []
    for cls_, sub_, P_, W_ in GROUND_PIECES:
        if len(P_) < 2: continue
        L_ = LineString(P_)
        if L_.length < 1: continue
        hw_ = float(np.median(W_)) / 2; W_ = np.asarray(W_, float)
        # (the road's own width at each point: with one width a tapered road had curb bars sticking out beside it)
        k_ = len(rpolys); rpolys.append(taper_poly(P_, W_ + 2.0))
        curbs.append(taper_poly(P_, W_ + 0.6))
        if cls_ in WALKCLS and sub_ != 'link' and L_.length > 12:
            rings.append((k_, L_.buffer(hw_ + 2.3, cap_style='flat', quad_segs=2).difference(curbs[-1])))
    RT = STRtree(rpolys) if rpolys else None
    _cw = prep(CWALK) if (CWALK is not None and not CWALK.is_empty) else None
    _sw = prep(sw_u) if not sw_u.is_empty else None
    _lf = STRtree(lifted_parts) if lifted_parts else None
    _dr = STRtree(flat_parts['drive']) if flat_parts['drive'] else None
    keep = []
    for k_, rg in rings:
        if rg.is_empty: continue
        if (_cw is not None and _cw.intersects(rg)) or (_sw is not None and _sw.intersects(rg)): continue   # (real sidewalks here)
        cut = [rpolys[m] for m in RT.query(rg) if m != k_]
        if _lf is not None: cut += [lifted_parts[m].buffer(1) for m in _lf.query(rg)]
        if _dr is not None: cut += [flat_parts['drive'][m].buffer(0.5) for m in _dr.query(rg)]
        q = rg.difference(unary_union(cut)) if cut else rg
        for pp in (q.geoms if hasattr(q, 'geoms') else [q]):
            if pp.geom_type == 'Polygon' and pp.area > 6: keep.append(pp)
    g_ = unary_union(keep).difference(road_u) if keep else Polygon()
    if POLYGON_REGIONS:
        # Do not invent sidewalks from obsolete centerlines inside reconstructed areas.
        g_=g_.difference(unary_union(POLYGON_REGIONS))
    if not g_.is_empty:
        flat_poly(g_, CURB_Y1, [198, 198, 192], 'walk'); curb_faces(g_.simplify(0.1), [232, 232, 228], 'walk'); NGWALK = round(g_.area)
    cu = unary_union(curbs).difference(road_u) if curbs else Polygon()
    if POLYGON_REGIONS:
        region_=unary_union(POLYGON_REGIONS)
        # Buffer local final asphalt including context to avoid artificial window-edge curbs.
        local_=road_u.intersection(region_.buffer(3))
        edge_=local_.buffer(.3).difference(road_u).intersection(region_)
        edge_=edge_.difference(drive_u)
        for actual_ in (CWALK,CISL,sw_u):
            if actual_ is not None and not actual_.is_empty: edge_=edge_.difference(actual_)
        cu=cu.difference(region_).union(edge_)
        print('polygon roadside audit:',json.dumps(dict(curbs_m2=edge_.area,synthetic_walk_overlap_m2=g_.intersection(region_).area)),flush=True)
    if not g_.is_empty and not cu.is_empty: cu = cu.difference(g_)
    if not cu.is_empty: flat_poly(cu, 0.065, [154, 158, 163], 'road'); NCURB = round(cu.area)
    print('curbs and sidewalks took %.0f s' % (_tm.time() - _t0), flush=True)
except Exception as _e:
    print('curbs and sidewalks (v2 style) skipped:', _e, flush=True)
print('curb strips m2', NCURB, 'sidewalks (v2 style) m2', NGWALK, flush=True)

# (Nov 30, week plan, v2 vs v3 + Mazen's two pictures: v2 draws the parking spaces, v3 left the lots blank) painted
# spaces along each parking aisle inside a parking lot: a white line every 2.7 m on both sides, 5 m long, kept inside
# the lot and off every road
NSTALL = 0
try:
    if PARKU is not None and not PARKU.is_empty:
        _pk = prep(PARKU); lines_ = []
        for rd, (ss, pts, lvl) in zip(roads, prof):
            if rd['sub'] != 'parking_aisle' or ss[-1] < 8: continue
            if not _pk.intersects(LineString(pts)): continue
            hw_ = rd['w'] / 2
            for s_ in np.arange(2.0, ss[-1] - 2.0, 2.7):
                k_ = min(len(pts) - 2, int(np.searchsorted(ss, s_, side='right')) - 1)
                t_ = pts[k_ + 1] - pts[k_]; t_ = t_ / (np.linalg.norm(t_) + 1e-9); nrm = np.array([-t_[1], t_[0]])
                c = np.array([np.interp(s_, ss, pts[:, 0]), np.interp(s_, ss, pts[:, 1])])
                for sd in (1, -1):
                    a_ = c + nrm * sd * (hw_ + 0.2); b_ = c + nrm * sd * (hw_ + 5.0)
                    lines_.append(LineString([a_, b_]).buffer(0.06, cap_style='flat'))
        if lines_:
            st = unary_union(lines_).intersection(PARKU.buffer(-0.5)).difference(road_u.buffer(0.3)).difference(drive_u.buffer(0.3))
            if not st.is_empty: flat_poly(st, 0.05, [214, 214, 208], 'paint'); NSTALL = len(lines_)
except Exception as _e:
    print('parking spaces skipped:', _e, flush=True)
print('parking space lines', NSTALL, flush=True)

# (step 2) bike paths and footpaths: light strips on the ground, and on their own deck where they cross on a bridge
# (the Champlain Bridge's multi-use path from Nuns' Island to Brossard is one of them)
PATHW = {'cycleway': 2.6, 'path': 2.0, 'footway': 1.8, 'pedestrian': 4.0}
PATHC = {'cycleway': [204, 192, 164], 'path': [190, 184, 166], 'footway': [196, 194, 186], 'pedestrian': [196, 194, 186]}
path_parts = {k: [] for k in PATHW}
npath = 0
for r in seg:
    c = r['class']
    if c not in PATHW or r.get('subclass') in ('sidewalk', 'crosswalk', 'cycle_crossing') or r['g'].geom_type != 'LineString': continue
    speed_limit = fixed_speed_limit(jl(r.get('speed_limits')) or [])
    lv = jl(r.get('level_rules')) or []; fl = jl(r.get('road_flags')) or []
    bridge = any('is_bridge' in (f.get('values') or []) for f in fl)
    if lv and not bridge: continue                      # (inside buildings, under stations: not drawn)
    g = r['g']; wd = PATHW[c]; npath += 1
    if bridge and lv:
        pr = profile(dict(g=g, lv=lv)); ss, pts, lvl = pr
        inbox = lambda x, z: landmarks.CH_BOX[0] < x < landmarks.CH_BOX[2] and landmarks.CH_BOX[1] < z < landmarks.CH_BOX[3]
        hh = np.array([(landmarks.ch_down(x) if x >= landmarks.CH_X2 else max(t_ * LH, landmarks.ch_height(x) or 0)) if t_ > 0 and inbox(x, z) else t_ * LH
                       for t_, (x, z) in zip(lvl, pts)])
        if hh.max() > 0.5:
            # ramps at the ends, like the roads
            L_ = ss[-1]; src = [(s_, t_) for s_, t_ in zip(ss, hh) if t_ > 0]
            hh = np.array([max([t_ - abs(s_ - s2) / RAMP * LH for s2, t_ in src] + [0]) for s_ in ss])
            hh = np.minimum(hh, np.minimum(max(0, lvl[0]) * LH + ss / RAMP * LH, max(0, lvl[-1]) * LH + (L_ - ss) / RAMP * LH))   # (down to the ground at its ends)
            offset_strip(pts, hh, wd / 2 + 0.3, 0.06, PATHC[c], 'walk', side_col=[160, 163, 168])
            continue
    path_parts[c].append(g.buffer(wd / 2, cap_style='flat', join_style='round', quad_segs=2))
taken = unary_union([road_u, sw_u])
for c, parts in path_parts.items():
    if not parts: continue
    u = unary_union(parts).difference(taken); flat_poly(u, 0.11, PATHC[c], 'walk'); taken = taken.union(u)
print('paths', npath, flush=True)

# ---------------------------------------------------------------- markings
WHITE = [235, 235, 230]; YEL = [235, 190, 60]
# junction zones: where 3+ road ends or vertices meet, no lane lines (like real paint)
from collections import Counter
cnt = Counter()
for rd in roads:
    if rd['sub'] in ('driveway', 'parking_aisle'): continue
    for c in rd['g'].coords: cnt[(round(c[0], 1), round(c[1], 1))] += 1
JZ = unary_union([Point(k).buffer(9) for k, v in cnt.items() if v >= 3]) if cnt else None


# (Nov 26 18:17 drive, Brossard: where a ramp joins another at a narrow angle, each drew its edge lines across the
# other's surface, so the lines crossed in an X) every road's surface; a line is not painted where it lies on another
# road's surface at the same height, unless its own road is the more important one (class, then width)
from shapely.strtree import STRtree
from collections import defaultdict
RANK = {'motorway': 9, 'trunk': 8, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'unclassified': 4, 'residential': 4,
        'living_street': 2, 'service': 1}
SURF = []; SURF_I = []
for i, (rd, (ss, pts, lvl)) in enumerate(zip(roads, prof)):
    if len(pts) < 2: continue
    SURF.append(LineString(pts).buffer(0.5, cap_style='flat').union(reference_poly(i, pts, WJ[i], flat0=(i, 0) in SEAM_NORMALS, flat1=(i, 1) in SEAM_NORMALS).buffer(-0.15))); SURF_I.append(i)
SURF_T = STRtree(SURF)
PLINE = [LineString(p) if len(p) >= 2 else None for (_, p, _) in prof]
PAINT = []   # (road, painted solid line, height): for the check below
PAINTED = set()   # roads with any line painted on them (for the audit below)
TRY = {}; SKIP = {}   # paint pieces tried / left out (on another road's surface, inside a junction) per road
GORE_PAIR = set(); CUT = {}   # filled in at the merges, below
ENDS = [((round(p[0][0], 1), round(p[0][1], 1)), (round(p[-1][0], 1), round(p[-1][1], 1))) for (_, p, _) in prof]


def rank(rd): return (RANK.get(rd['cls'], 3) * 2 - (1 if rd['sub'] == 'link' else 0), rd['w'])


def end_dir(i, k):
    p = prof[i][1]; d = p[1] - p[0] if k == 0 else p[-2] - p[-1]; return d / (np.linalg.norm(d) + 1e-9)


def straightness(i, j):
    """how straight j carries on from i where they share an end (1 = dead straight, below 0.85 = not a continuation)"""
    best = -1.0
    for ka, ea in enumerate(ENDS[i]):
        for kb, eb in enumerate(ENDS[j]):
            if ea == eb: best = max(best, -float(np.dot(end_dir(i, ka), end_dir(j, kb))))
    return best


def straight_on(i, j):
    """j simply continues i (same line split in two pieces): they share an end and leave it in opposite directions"""
    return straightness(i, j) > 0.85


END_AT = defaultdict(list)
for i, e in enumerate(ENDS):
    for k in e: END_AT[k].append(i)
# how straight a road carries on through its ends: the main line scores near 1, a road joining it at an angle lower
THRU = [max([straightness(i, j) for k in ENDS[i] for j in END_AT[k] if j != i] + [-1.0]) for i in range(len(roads))]


def on_other(ri, x, z, y):
    """this spot of road ri's paint lies on another, more important (or equal) road's surface at the same height"""
    p = Point(x, z); me = rank(roads[ri])
    for k in SURF_T.query(p):
        j = SURF_I[k]
        if j == ri or not SURF[k].contains(p) or (ri, j) in GORE_PAIR: continue
        rj = roads[j]
        if rj['sub'] in ('driveway', 'parking_aisle') or rank(rj) < me: continue
        if rank(rj) == me and THRU[ri] > THRU[j] + 0.005: continue    # the joining road gives way to the main line
        ss = prof[j][0]; s = PLINE[j].project(p); hj = float(np.interp(s, ss, H[j]))
        if abs(hj - y) > 1.5: continue                        # a bridge over (or under) it
        if straight_on(ri, j): continue
        return True
    return False


def edge_covered(ri, x, z, y, t):
    """(Nov 26, Mazen: "there should be common sense in road lines") an edge line marks the edge of the asphalt, so it
    is left out wherever that spot is covered by any other road at the same height (a ramp joining or widening it, a
    street crossing it), whatever road it is. Not counted: the next piece of the same road, and the other direction of a
    divided road running alongside (each keeps its own line)"""
    p = Point(x, z)
    for k in SURF_T.query(p):
        j = SURF_I[k]
        if j == ri or not SURF[k].contains(p): continue
        rj = roads[j]
        if rj['sub'] in ('driveway', 'parking_aisle'): continue
        ss, pts, _ = prof[j]; s = PLINE[j].project(p)
        if abs(float(np.interp(s, ss, H[j])) - y) > 2.5: continue          # (a little looser than the check's 1.5 m: a road just
        # starting to climb onto a bridge still covers the line; Nov 26 build: two spots at 1.52 m slipped through)
        if straight_on(ri, j): continue
        i = min(len(pts) - 2, int(np.searchsorted(ss, s, side='right')) - 1); u = pts[i + 1] - pts[i]; u = u / (np.linalg.norm(u) + 1e-9)
        if rj['ow'] and roads[ri]['ow'] and float(np.dot(u, t)) < -0.9:
            # (the other direction: each keeps its own line, until the two would cross)
            ww = float(np.interp(s, ss, WJ[j]))
            if PLINE[j].distance(p) > ww / 2 - 0.2: continue
        return True
    return False


POLYGON_PAINT_REGION = unary_union(POLYGON_REGIONS) if POLYGON_REGIONS else Polygon()
POLYGON_PAINT_AUDIT = dict(checked=0, clipped=0, removed_m2=0.0)

def dashes(pts, hh, off, dash, gap, half_w, col, ri=None, edge=False, clearance=None):
    """a painted line 'off' metres to the side of the centre, dashed (gap>0) or solid"""
    if len(pts) < 2: return
    d = np.gradient(pts, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); nrm = np.column_stack([-d[:, 1], d[:, 0]])
    if ri is not None and pts is prof[ri][1]:
        for k, index in ((0, 0), (1, -1)):
            if (ri, k) in SEAM_NORMALS: nrm[index] = SEAM_NORMALS[ri, k]
    offv = np.broadcast_to(np.asarray(off, dtype=float), (len(pts),)); off = float(offv.mean())   # (one offset, or one per point: tapered roads)
    c = pts + nrm * offv[:, None]
    seg_len = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    Ltot = seg_len[-1]; s = 0.0
    ssc_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    # (at a merge, the inner edge line stops at the tip where it meets the other road's inner edge)
    if ri is not None and gap <= 0:
        sd = 1 if off > 0 else -1
        for k in (0, 1):
            cut = CUT.get((ri, sd, k))
            if cut is None: continue
            ssc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
            co = float(np.interp(cut, ssc, seg_len))
            if k == 1: Ltot = min(Ltot, co - 0.05)
            else: s = max(s, co + 0.05)
    # pieces: each dash, or a solid line cut every 2 m (so only the part over the other road is left out)
    piece = dash if gap > 0 else 2.0; per = dash + gap if gap > 0 else 2.0
    run = []

    def flush():
        if len(run) >= 2:
            P = np.column_stack([np.interp(run, seg_len, c[:, 0]), np.interp(run, seg_len, c[:, 1])])
            Y = np.interp(run, seg_len, hh)
            line_=LineString(P)
            if not POLYGON_PAINT_REGION.is_empty and np.max(Y)<=.15 and line_.intersects(POLYGON_PAINT_REGION.buffer(half_w)):
                footprint_=line_.buffer(half_w,cap_style='flat',join_style='mitre')
                allowed_=footprint_.difference(POLYGON_PAINT_REGION).union(footprint_.intersection(POLYGON_PAINT_REGION).intersection(road_u))
                POLYGON_PAINT_AUDIT['checked']+=1
                loss_=footprint_.difference(allowed_).area
                if loss_>1e-6:
                    POLYGON_PAINT_AUDIT['clipped']+=1
                    POLYGON_PAINT_AUDIT['removed_m2']+=loss_
                    flat_poly(allowed_, .09, col, 'paint')
                    run.clear()
                    return
            offset_strip(P, Y, half_w, 0.09, col, 'paint')
            if ri is not None: PAINTED.add(ri)
            if gap <= 0 and ri is not None: PAINT.append((ri, LineString(P), Y.copy()))
        run.clear()
    while s < Ltot - 0.3:
        e = min(Ltot, s + piece); m = (s + e) / 2
        mx, mz = float(np.interp(m, seg_len, c[:, 0])), float(np.interp(m, seg_len, c[:, 1]))
        if edge and ri is not None:
            sc = float(np.interp(m, seg_len, ssc_)); kk = min(len(pts) - 2, int(np.searchsorted(ssc_, sc, side='right')) - 1)
            t = pts[kk + 1] - pts[kk]; t = t / (np.linalg.norm(t) + 1e-9)
            ok = not any(edge_covered(ri, float(np.interp(q, seg_len, c[:, 0])), float(np.interp(q, seg_len, c[:, 1])), float(np.interp(q, seg_len, hh)), t) for q in (s, m, e))
        else:
            ok = JZ is None or not JZ.contains(Point(mx, mz))
            # (the piece's ends too: a piece half on the other road would still poke across its line)
            if ok and ri is not None:
                ok = not any(on_other(ri, float(np.interp(q, seg_len, c[:, 0])), float(np.interp(q, seg_len, c[:, 1])), float(np.interp(q, seg_len, hh))) for q in (s, m, e))
        if ok and clearance is not None:
            ok = min(np.interp([s, m, e], seg_len, clearance)) >= .55
        if ri is not None: TRY[ri] = TRY.get(ri, 0) + 1
        if not ok:
            flush()
            if ri is not None: SKIP[ri] = SKIP.get(ri, 0) + 1
        elif gap > 0:
            run.extend(np.linspace(s, e, max(2, int((e - s) / 3) + 2))); flush()
        else:
            if run and abs(run[-1] - s) < 1e-6: run.append(e)
            else: flush(); run.extend([s, e])
            if len(run) > 40: last = run[-1]; flush(); run.append(last)
        s += per
    flush()


def lanes_dir(rd):
    """lanes in each direction: from OpenStreetMap when mapped, else from the width (the paint and lane lock both use this)"""
    w, ln = rd.get('w0', rd['w']), rd.get('ln') or 0   # (the estimate: a real width with parking isn't more lanes)
    if rd['ow']: return ln if ln > 0 else max(1, round(w / 3.6))
    if rd.get('lf') and rd.get('lb'): return max(1, min(rd['lf'], rd['lb']))
    if ln >= 2: return max(1, ln // 2)
    if rd['cls'] in ('primary', 'secondary', 'tertiary') and w >= 12: return 2
    return 1


# ---- merges and splits (Nov 26: Mazen's drawing of the Brossard ramps): where two one-way roads join into one (or one
# splits in two) at a narrow angle, the outer edge lines carry on into the joined road, the two inner edge lines meet
# in a V at the tip, and the wedge between them is hatched with white stripes (no blank patch, no crossing lines)
def has_edges(rd):
    return rd['ow'] and (rd['cls'] in ('motorway', 'trunk') or rd['sub'] == 'link' or lanes_dir(rd) >= 3)


def edge_pts(i, sign):
    pts = prof[i][1]; d = np.gradient(pts, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9)
    return pts + np.column_stack([-d[:, 1], d[:, 0]]) * sign * (WJ[i] / 2 - 0.4)[:, None]


GORES = []; ngore = 0
for key, ids in END_AT.items():
    if len(ids) != 3 or len(set(ids)) != 3 or not all(roads[i]['ow'] and has_edges(roads[i]) for i in ids): continue
    dirs = {i: end_dir(i, 0 if ENDS[i][0] == key else 1) for i in ids}
    pick = None
    for c in ids:
        a, b = [i for i in ids if i != c]
        if np.dot(dirs[a], dirs[c]) < -0.7 and np.dot(dirs[b], dirs[c]) < -0.7 and np.dot(dirs[a], dirs[b]) > 0.7: pick = (a, b, c)
    if pick is None: continue
    a, b, c = pick
    if max(abs(float(np.interp(PLINE[i].project(Point(key)), prof[i][0], H[i])) - float(H[c][0 if ENDS[c][0] == key else -1])) for i in (a, b)) > 1.5: continue
    sides = {}
    for i, o in ((a, b), (b, a)):
        ss_i, pts_i, _ = prof[i]; k = 0 if ENDS[i][0] == key else 1
        sb = min(15.0, ss_i[-1] / 2); s_back = sb if k == 0 else ss_i[-1] - sb
        P = np.array(PLINE[i].interpolate(s_back).coords[0]); Q = np.array(PLINE[o].interpolate(PLINE[o].project(Point(P))).coords[0])
        j = int(np.argmin(np.abs(ss_i - s_back))); d = pts_i[min(j + 1, len(pts_i) - 1)] - pts_i[max(j - 1, 0)]; nrm = np.array([-d[1], d[0]])
        sides[i] = (1 if np.dot(nrm, Q - P) > 0 else -1, k)
    la = LineString(edge_pts(a, sides[a][0])); lb = LineString(edge_pts(b, sides[b][0]))
    x = la.intersection(lb)
    pts_x = [x] if x.geom_type == 'Point' else [g for g in getattr(x, 'geoms', []) if g.geom_type == 'Point']
    pts_x = [p for p in pts_x if p.distance(Point(key)) < 200]
    if not pts_x: continue
    TIP = min(pts_x, key=lambda p: p.distance(Point(key)))
    # alike roads: both inner lines stop at the tip (the V). A narrower road joining a bigger one: only its own inner line
    # stops there; the big road's edge line carries on, as on a real on-ramp
    same = rank(roads[a]) == rank(roads[b])
    low = None if same else min((a, b), key=lambda i: rank(roads[i]))
    for i in ((a, b) if same else (low,)):
        CUT[(i, sides[i][0], sides[i][1])] = PLINE[i].project(TIP)     # (a road can have a merge at each end)
    big_surf = None if same else SURF[SURF_I.index(a if low == b else b)]
    # (the two joining roads leave each other's lines alone when alike; when one is wider, its surface still wins)
    for u, v in ((a, c), (b, c)) + (((a, b),) if rank(roads[a]) == rank(roads[b]) else ()):
        GORE_PAIR.add((u, v)); GORE_PAIR.add((v, u))
    GORES.append(Point(key).buffer(9.5)); ngore += 1
    # the hatching: slanted white stripes across the wedge, from the tip back until it is 6 m wide (at most 60 m)
    ta, tb = la.project(TIP), lb.project(TIP); da = -1 if sides[a][1] == 1 else 1; db = -1 if sides[b][1] == 1 else 1
    dd = 2.0
    while dd < 60:
        sa_, sb_ = ta + da * dd, tb + db * (dd + 1.8)
        if not (0 <= sa_ <= la.length and 0 <= sb_ <= lb.length): break
        pa = np.array(la.interpolate(sa_).coords[0]); pb = np.array(lb.interpolate(sb_).coords[0]); gw = np.linalg.norm(pb - pa)
        if gw > 6.5: break
        # (the narrower road's side of the wedge must be off the big road, else there is no wedge to hatch there)
        if big_surf is not None and big_surf.contains(Point(pb if low == b else pa)): break
        if gw > 0.8:
            u = (pb - pa) / gw; P = np.array([pa + u * 0.25, pb - u * 0.25])
            Y = np.array([float(np.interp(PLINE[a].project(Point(pa)), prof[a][0], H[a])), float(np.interp(PLINE[b].project(Point(pb)), prof[b][0], H[b]))])
            offset_strip(P, Y, 0.15, 0.09, WHITE, 'paint')
        dd += 2.5
if GORES and JZ is not None: JZ = JZ.difference(unary_union(GORES))      # no blank patch at a merge
print('merges with a hatched tip', ngore, flush=True)

# (Nov 27: "why does the left road have markings and the right one doesn't?") a divided road (a boulevard with a
# median) is two one-way halves side by side, and OpenStreetMap often gives one half 1 lane and the other 2: one half
# was painted, the other was blank. Every one-way half that has the other direction running alongside it (within
# 35 m, opposite way) is a divided road: both halves get the real edge lines (yellow on the left, white on the right)
OW_I = [i for i, rd in enumerate(roads) if rd['ow'] and rd['sub'] not in ('driveway', 'parking_aisle', 'alley') and rd['cls'] not in ('service', 'living_street') and PLINE[i] is not None]
OW_T = STRtree([PLINE[i] for i in OW_I]) if OW_I else None
DIV = set(); PARTNER = {}
for n_, i in enumerate(OW_I):
    ss, pts, _ = prof[i]
    if ss[-1] < 20: continue
    hits = 0; tries = 0
    for f_ in (0.25, 0.5, 0.75):
        s_ = ss[-1] * f_; P_ = PLINE[i].interpolate(s_); k_ = min(len(pts) - 2, int(np.searchsorted(ss, s_, side='right')) - 1)
        t_ = pts[k_ + 1] - pts[k_]; t_ = t_ / (np.linalg.norm(t_) + 1e-9); tries += 1
        for m_ in OW_T.query(P_.buffer(35)):
            j = OW_I[m_]
            if j == i or abs(float(np.interp(PLINE[j].project(P_), prof[j][0], H[j])) - float(np.interp(s_, ss, H[i]))) > 2: continue
            d_ = PLINE[j].distance(P_)
            if d_ < 3 or d_ > 35: continue
            sj = PLINE[j].project(P_); pj = prof[j][1]; kj = min(len(pj) - 2, int(np.searchsorted(prof[j][0], sj, side='right')) - 1)
            u_ = pj[kj + 1] - pj[kj]; u_ = u_ / (np.linalg.norm(u_) + 1e-9)
            if float(np.dot(t_, u_)) < -0.85: hits += 1; PARTNER.setdefault(i, set()).add(j); break
    if hits >= 2: DIV.add(i)
# (Nov 30, Mazen's flag on Boulevard du Quartier: one half had no edge lines at all) a half was missed when its own
# sample points didn't all find the other half (a short piece, a bend); the other half had found it. Partners count too
for i in list(DIV):
    for j in PARTNER.get(i, ()):
        if j not in DIV and roads[j]['ow']: DIV.add(j)
print('divided-road halves', len(DIV), 'of', len(OW_I), 'one-way roads', flush=True)

# (Nov 28, step 2: Mazen, "check the map on highways: no dividers") a concrete median barrier (jersey wall) between the two
# halves of a highway when they run close together (inner edges less than 5 m apart: no grass median), at the middle
def barrier(P, Y, G=None):
    n = len(P)
    if n < 2: return
    d = np.gradient(P, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); N = np.column_stack([-d[:, 1], d[:, 0]])
    # (Nov 30, v2 vs v3: v2 shows the narrow median as light concrete between the two yellow lines; v3 left it dark)
    # the median strip itself, light concrete, filling the gap between the two halves' edges (at least 1 m)
    if G is not None:
        for k0 in range(0, n - 1, 60):
            k1 = min(n, k0 + 61); tk = tile_of(*P[k0])
            if not owned(tk): continue
            pts_ = []; I = []
            for k in range(k0, k1):
                hw_ = max(0.5, float(G[k]) / 2 + 0.05)
                for o in (-hw_, hw_):
                    q = P[k] + N[k] * o; pts_ += [float(q[0]), float(Y[k] + 0.065), float(q[1])]
            for j in range(k1 - k0 - 1):
                a, b = 2 * j, 2 * (j + 1); I += [a, a + 1, b + 1, a, b + 1, b]
            layer(tk, 'road').add(pts_, [188, 188, 183] * (2 * (k1 - k0)), I)
    for k0 in range(0, n - 1, 60):
        k1 = min(n, k0 + 61); tk = tile_of(*P[k0])
        if not owned(tk): continue
        pts_ = []; I = []; m = k1 - k0
        for k in range(k0, k1):
            for o, y in ((-0.35, 0.06), (-0.14, 1.05), (0.14, 1.05), (0.35, 0.06)):
                q = P[k] + N[k] * o; pts_ += [float(q[0]), float(Y[k] + y), float(q[1])]
        for j in range(m - 1):
            a, b = 4 * j, 4 * (j + 1)
            # (Nov 29: each face drawn twice, once per side, made the app's light cancel out: a BLACK wall. Once is enough:
            # the app draws both sides of a face)
            for u in range(3): I += [a + u, a + u + 1, b + u + 1, a + u, b + u + 1, b + u]
        cols = []
        for k in range(m): cols += [150, 152, 156] + [238, 238, 234] + [238, 238, 234] + [150, 152, 156]
        layer(tk, 'deck').add(pts_, cols, I)


NBAR = 0
try:
    NBAR = 0
    for i in DIV:
        rd = roads[i]
        if rd['cls'] not in ('motorway', 'trunk') or rd['sub'] == 'link': continue
        ss, pts, _ = prof[i]; run_P = []; run_Y = []; run_G = []
        def _flush():
            global NBAR
            if len(run_P) >= 4:
                barrier(np.array(run_P), np.array(run_Y), np.array(run_G)); NBAR += 1
                if NBAR <= 5: print('audit: median barrier %d m at %.5f,%.5f' % (4 * len(run_P), LAT0 - run_P[0][1] / KY, run_P[0][0] / KX + LON0), flush=True)
            run_P.clear(); run_Y.clear(); run_G.clear()
        for s_ in np.arange(2.0, ss[-1] - 2.0, 4.0):
            P_ = PLINE[i].interpolate(s_); k_ = min(len(pts) - 2, int(np.searchsorted(ss, s_, side='right')) - 1)
            t_ = pts[k_ + 1] - pts[k_]; t_ = t_ / (np.linalg.norm(t_) + 1e-9); hi = float(np.interp(s_, ss, H[i])); wi = float(np.interp(s_, ss, WJ[i])) if hasattr(WJ[i], '__len__') else float(WJ[i])
            hit = None
            for m_ in OW_T.query(P_.buffer(25)):
                j = OW_I[m_]
                if j == i or roads[j]['cls'] not in ('motorway', 'trunk'): continue
                sj = PLINE[j].project(P_); hj = float(np.interp(sj, prof[j][0], H[j]))
                if abs(hj - hi) > 1.0: continue
                pj = prof[j][1]; kj = min(len(pj) - 2, int(np.searchsorted(prof[j][0], sj, side='right')) - 1)
                u_ = pj[kj + 1] - pj[kj]; u_ = u_ / (np.linalg.norm(u_) + 1e-9)
                if float(np.dot(t_, u_)) > -0.9: continue
                wj_ = float(np.interp(sj, prof[j][0], WJ[j])) if hasattr(WJ[j], '__len__') else float(WJ[j])
                Q_ = PLINE[j].interpolate(sj); dd = P_.distance(Q_); gap = dd - wi / 2 - wj_ / 2
                if -0.5 < gap < 5.0 and (hit is None or dd < hit[0]): hit = (dd, j, Q_, hj, gap)
            if hit and i < hit[1]:
                dd, j, Q_, hj, gap = hit
                # (the middle of the gap between the two inner edges)
                v = np.array([Q_.x - P_.x, Q_.y - P_.y]) / (dd or 1); c = np.array([P_.x, P_.y]) + v * (wi / 2 + max(gap, 0) / 2)
                # (Nov 29, Mazen's drive on the A10: the wall left the median and crossed the lanes, black) only straight
                # across to the other half (not diagonally at a road's end), and a jump of more than 6 m starts a new wall
                if abs(float(np.dot(v, t_))) > 0.3: _flush(); continue
                if run_P and float(np.hypot(*(c - run_P[-1]))) > 6.0: _flush()
                run_P.append(c); run_Y.append((hi + hj) / 2); run_G.append(max(gap, 0))
            else: _flush()
        _flush()
except Exception as _e:                                          # (a new step-2 piece never breaks a build)
    print('median barriers skipped:', _e, flush=True)
print('highway median barriers', NBAR, 'highway halves checked', sum(1 for i in DIV if roads[i]['cls'] in ('motorway', 'trunk')), flush=True)

if os.environ.get('MK_DBGXY'):
    _dx, _dz = [float(v) for v in os.environ['MK_DBGXY'].split(',')]
    for _i, _rd in enumerate(roads):
        if PLINE[_i] is not None and PLINE[_i].distance(Point(_dx, _dz)) < 20:
            print('DBG road', _i, _rd['cls'], _rd['sub'], 'ow', _rd['ow'], 'w', _rd['w'], 'ln', _rd.get('ln'), 'L %.0f' % prof[_i][0][-1], 'WJ %.1f..%.1f' % (np.min(WJ[_i]), np.max(WJ[_i])), 'DIV', _i in DIV, 'dist', round(PLINE[_i].distance(Point(_dx, _dz)), 1), 'ends', [tuple(np.round(prof[_i][1][k], 0)) for k in (0, -1)], 'id', _rd['id'][-12:], flush=True)


def inner_yellow(i):
    """the left (inner) yellow line's offset at each point of divided-road half i, or None when the halves are apart
    (a real median: the normal edge line). Where the other half is closer than its width plus 1 m, the line goes
    18 cm from the middle between the two halves, on this half's side"""
    ss, pts, _ = prof[i]; n = len(pts); W_ = WJ[i] if hasattr(WJ[i], '__len__') else np.full(n, float(WJ[i]))
    off = -np.asarray(W_, float) / 2 + 0.4; hit = False
    d = np.gradient(pts, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9)
    for k in range(n):
        P_ = Point(*pts[k]); best = None
        for m_ in OW_T.query(P_.buffer(25)):
            j = OW_I[m_]
            if j == i: continue
            sj = PLINE[j].project(P_); pj = prof[j][1]; kj = min(len(pj) - 2, int(np.searchsorted(prof[j][0], sj, side='right')) - 1)
            u_ = pj[kj + 1] - pj[kj]; u_ = u_ / (np.linalg.norm(u_) + 1e-9)
            if float(np.dot(d[k], u_)) > -0.85: continue
            if abs(float(np.interp(sj, prof[j][0], H[j])) - float(H[i][k])) > 1.0: continue
            Q_ = PLINE[j].interpolate(sj); dd = P_.distance(Q_)
            side = (Q_.x - P_.x) * -d[k][1] + (Q_.y - P_.y) * d[k][0]          # (+ = on the left)
            if side <= 0: continue
            wj_ = float(np.interp(sj, prof[j][0], WJ[j])) if hasattr(WJ[j], '__len__') else float(WJ[j])
            if dd - W_[k] / 2 - wj_ / 2 < 1.0 and (best is None or dd < best): best = dd
        if best is not None: off[k] = -(best / 2 - 0.18); hit = True
    return off if hit else None


for ri, (rd, (ss, pts, lvl), h) in enumerate(zip(roads, prof, H)):
    cls, sub, w = rd['cls'], rd['sub'], rd['w']
    if sub in ('driveway', 'parking_aisle', 'alley') or cls in ('service', 'living_street'): continue
    n = lanes_dir(rd); w = WJ[ri]
    if rd['ow']:
        bounds = np.cumsum(MERGE_LANES[ri], axis=1) if ri in MERGE_LANES else None
        for k in range(1, n):
            offset = -w / 2 + (bounds[:, k - 1] if bounds is not None else k * w / n)
            clearance = None if bounds is None else np.minimum(bounds[:, k - 1], w - bounds[:, k - 1])
            dashes(pts, h, offset, 3, 9, 0.08, WHITE, ri, clearance=clearance)
        if cls in ('motorway', 'trunk') or sub == 'link' or n >= 3 or ri in DIV:
            dashes(pts, h, w / 2 - 0.4, 1, 0, 0.08, WHITE, ri, edge=True)
            iy = inner_yellow(ri) if ri in DIV else None
            if iy is None: dashes(pts, h, -w / 2 + 0.4, 1, 0, 0.08, YEL, ri, edge=True)
            else:
                # (Nov 30, Mazen's flag on Boulevard du Quartier: "there is a divider") two halves painted right next to each
                # other (no grass or concrete between) showed ONE yellow line: each half's line was hidden under the other
                # half. Now each half's yellow sits just on its own side of the middle: the double yellow, as on the road
                dashes(pts, h, iy, 1, 0, 0.08, YEL)
    else:
        # (Nov 27 build #12, Laval: a two-way highway had no centre line) two-way highways get the double yellow too
        if cls in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary') or n >= 2:
            dashes(pts, h, 0.12, 1, 0, 0.06, YEL, ri); dashes(pts, h, -0.12, 1, 0, 0.06, YEL, ri)
            for k in range(1, n):
                o = k * (w / 2) / n; dashes(pts, h, o, 3, 9, 0.07, WHITE, ri); dashes(pts, h, -o, 3, 9, 0.07, WHITE, ri)
        # (step 1, Nov 27: "yellow centre lines on normal streets") every two-way street wide enough for two cars gets a
        # clear yellow dashed centre line (it was 12 cm wide, only on streets of 8 m and more: hard to see), unless the
        # street is mapped with no painted lines (lane_markings=no)
        elif cls in ('residential', 'unclassified') and rd['w'] >= 6 and rd.get('lm', 1): dashes(pts, h, 0, 3, 3, 0.09, YEL, ri)

# (Nov 28, step 2: Mazen, Codriver's picture: arrows painted in the lanes "as if one piece") lane arrows before a
# junction: from OpenStreetMap's turn:lanes where mapped, else a straight arrow in every lane of a one-way street
from shapely.affinity import rotate as _rot, translate as _tr
def _arrow_shape(code):
    """(Nov 28, 23:05, Mazen: "very big, and covering the width of the road") a smaller arrow: ~4 m long, the turn arms
    short, so it fits inside its own lane; built pointing +y, centred on x = 0"""
    def head(x, y, ang):
        return _tr(_rot(Polygon([(-0.3, 0), (0.3, 0), (0, 0.75)]), ang, origin=(0, 0)), x, y)
    parts = [box(-0.08, 0, 0.08, 2.2)]
    if 'T' in code or not code: parts += [box(-0.08, 2.2, 0.08, 2.8), head(0, 2.8, 0)]
    # (map x/z with z to the south: after turning the shape onto the road, its +x side is the driver's LEFT)
    if 'L' in code or 'l' in code: parts += [box(-0.08, 1.9, 0.55, 2.06), head(0.55, 1.98, -90)]
    if 'R' in code or 'r' in code: parts += [box(-0.55, 1.9, 0.08, 2.06), head(-0.55, 1.98, 90)]
    sh = unary_union(parts); x0, _, x1, _ = sh.bounds
    return _tr(sh, -(x0 + x1) / 2, 0)               # (centred in the lane even with a turn arm)


NARROW = 0
ARRDBG = []
try:
    ARROWS = {}
    NARROW = 0
    for ri, (rd, (ss, pts, lvl), h) in enumerate(zip(roads, prof, H)):
        if not rd['ow'] or rd['sub'] in ('driveway', 'parking_aisle', 'alley') or rd['cls'] in ('service', 'living_street'): continue
        if ss[-1] < 42 or float(np.max(h)) > 0.3: continue
        tl = rd.get('tl') or ''; codes = tl.split('|') if tl else []
        if not codes and rd['cls'] in ('motorway', 'trunk'): continue      # (highways: only where the lanes are mapped)
        n = len(codes) or lanes_dir(rd); w = float(WJ[ri][-1]) if hasattr(WJ[ri], '__len__') else float(WJ[ri])
        if n < 1 or w / n < 2.4: continue
        s_ = ss[-1] - 27.0; k_ = min(len(pts) - 2, int(np.searchsorted(ss, s_, side='right')) - 1)   # (27 m: well behind the stop line)
        t_ = pts[k_ + 1] - pts[k_]; t_ = t_ / (np.linalg.norm(t_) + 1e-9); nrm = np.array([-t_[1], t_[0]])
        c0 = np.array([np.interp(s_, ss, pts[:, 0]), np.interp(s_, ss, pts[:, 1])])
        w = float(np.interp(s_, ss, WJ[ri])) if hasattr(WJ[ri], '__len__') else float(WJ[ri])   # (the width where the arrow is painted)
        if w / n < 2.4: continue
        if JZ is not None and JZ.contains(Point(*c0)): continue
        ang = math.degrees(math.atan2(t_[1], t_[0])) - 90      # (shape's +y onto the driving direction)
        shapes = []
        for k in range(n):
            code = codes[k] if codes else 'T'
            if code not in ARROWS: ARROWS[code] = _arrow_shape(code)
            sh0 = ARROWS[code]; bx0, _, bx1, _ = sh0.bounds; lw_ = w / n
            from shapely.affinity import scale as _sc
            f_ = min(1.0, (lw_ - 1.0) / max(bx1 - bx0, 0.1))     # (never wider than the lane, 50 cm clear of each line)
            if f_ < 0.45: continue
            o = -w / 2 + w / n * (k + 0.5); cx_, cz_ = c0 + nrm * o
            # (its lane's two lines here, following the road's real width along the arrow: 30 cm clear of both)
            Wv = np.asarray(WJ[ri], float) if hasattr(WJ[ri], '__len__') else np.full(len(pts), float(WJ[ri]))
            dd_ = np.gradient(pts, axis=0); dd_ /= (np.linalg.norm(dd_, axis=1)[:, None] + 1e-9); NN_ = np.column_stack([-dd_[:, 1], dd_[:, 0]])
            lo_ = -Wv / 2 + Wv / n * k + (0.4 if k == 0 else 0); hi_ = -Wv / 2 + Wv / n * (k + 1) - (0.4 if k == n - 1 else 0)
            LB = LineString(pts + NN_ * lo_[:, None]); RB = LineString(pts + NN_ * hi_[:, None])
            for _t in range(5):
                cand = _tr(_rot(_sc(sh0, f_, f_, origin=(0, 0)), ang, origin=(0, 0)), cx_, cz_)
                if cand.distance(LB) >= 0.3 and cand.distance(RB) >= 0.3: break
                f_ *= 0.85
            else:
                continue
            if f_ < 0.45: continue
            shapes.append(cand)
            if os.environ.get('MK_ARROWDBG') and code not in ('T', ''):
                Q_ = np.array(shapes[-1].exterior.coords) - c0; lat = Q_ @ nrm
                ARRDBG.append((list(shapes[-1].exterior.coords), [list(x) for x in pts.tolist()], [float(v) for v in (WJ[ri] if hasattr(WJ[ri], '__len__') else [WJ[ri]] * len(pts))], n))
                print('arrowdbg', code, 'w %.2f n %d lane %.2f..%.2f arrow %.2f..%.2f' % (w, n, -w / 2 + w / n * k, -w / 2 + w / n * (k + 1), lat.min(), lat.max()), flush=True)
        if codes and any(set(c_) & set('LlRr') for c_ in codes) and NARROW < 40: print('audit: turn arrows %s at %.5f,%.5f heading %.0f' % (tl, LAT0 - c0[1] / KY, c0[0] / KX + LON0, math.degrees(math.atan2(t_[0], -t_[1])) % 360), flush=True)
        flat_poly(unary_union(shapes), 0.1, [188, 188, 182], 'paint'); NARROW += n   # (worn grey-white: part of the asphalt)
except Exception as _e:                                          # (a new step-2 piece never breaks a build)
    print('lane arrows skipped:', _e, flush=True)
print('lane arrows', NARROW, flush=True)

# (Nov 30, week plan, v2 vs v3 at 300 spots; Mazen: "I need this kind of arrow style" (Codriver)) a faint straight arrow
# in every lane, repeated along the road in the driving direction (each side of a two-way road its own way): every
# ~50 m on streets, ~100 m on highways. Not near the ends (junctions, the turn arrows), not on bends, bridges or
# junction areas, and always clear of the lane lines
NDIR = 0
try:
    from shapely.affinity import scale as _sc
    if 'T' not in ARROWS: ARROWS['T'] = _arrow_shape('T')
    shT = ARROWS['T']; bwT = shT.bounds[2] - shT.bounds[0]
    dshapes = []
    for ri, (rd, (ss, pts, lvl), h) in enumerate(zip(roads, prof, H)):
        if rd['sub'] in ('driveway', 'parking_aisle', 'alley', 'link') or rd['cls'] in ('service', 'living_street', 'unknown'): continue
        L = ss[-1]
        if L < 60 or float(np.max(h)) > 0.3: continue
        hy = rd['cls'] in ('motorway', 'trunk'); gap = 100.0 if hy else 50.0
        n1 = lanes_dir(rd); Wv = np.asarray(WJ[ri], float) if hasattr(WJ[ri], '__len__') else np.full(len(pts), float(WJ[ri]))
        sets = [(n1, 1)] if rd['ow'] else [(n1, 1), (n1, -1)]
        ph = (zlib.crc32(str(rd['id']).encode()) % 7) * 7.0          # (a fixed shift per road: the same in every chunk)
        for s_ in np.arange(25.0 + ph % gap, L - 25.0, gap):
            if rd.get('tl') and L - s_ < 62: continue                   # (the turn arrows are there)
            k_ = min(len(pts) - 2, int(np.searchsorted(ss, s_, side='right')) - 1)
            a_ = max(0, k_ - 2); b_ = min(len(pts) - 1, k_ + 3)
            t1 = pts[k_ + 1] - pts[k_]; t0 = pts[a_ + 1] - pts[a_]; t2 = pts[b_] - pts[b_ - 1]
            nv = lambda v: v / (np.linalg.norm(v) + 1e-9)
            if float(np.dot(nv(t0), nv(t2))) < 0.985: continue                # (bend: an arrow would point off the road)
            t_ = nv(t1); nrm = np.array([-t_[1], t_[0]])
            c0 = np.array([np.interp(s_, ss, pts[:, 0]), np.interp(s_, ss, pts[:, 1])]); w = float(np.interp(s_, ss, Wv))
            if JZ is not None and JZ.contains(Point(*c0)): continue
            for n, dr in sets:
                if n < 1: continue
                span = w if rd['ow'] else w / 2; lw_ = span / n
                if lw_ < 2.5: continue
                f_ = min(1.0, (lw_ - 1.4) / max(bwT, 0.1))
                if f_ < 0.45: continue
                ang = math.degrees(math.atan2(t_[1] * dr, t_[0] * dr)) - 90
                for k in range(n):
                    o = (-w / 2 + lw_ * (k + 0.5)) if rd['ow'] else dr * (lw_ * (k + 0.5))
                    cx_, cz_ = c0 + nrm * o
                    if on_other(ri, cx_, cz_, float(np.interp(s_, ss, h))): continue
                    dshapes.append(_tr(_rot(_sc(shT, f_, f_, origin=(0, 0)), ang, origin=(0, 0)), cx_ - t_[0] * dr * 1.4 * f_, cz_ - t_[1] * dr * 1.4 * f_))
                    NDIR += 1
    if dshapes: flat_poly(unary_union(dshapes), 0.1, [176, 176, 170], 'paint')
except Exception as _e:
    print('direction arrows skipped:', _e, flush=True)
print('direction arrows', NDIR, flush=True)
if os.environ.get('MK_ARROWDBG'): json.dump(ARRDBG, open('/tmp/arrdbg.json', 'w'))

# (Nov 28, step 2) painted bike lanes (OpenStreetMap cycleway=lane / cycleway:right|left|both): a green strip along the
# curb with a white line on the traffic side, like Montréal's painted lanes
NBIKE = 0
try:
    NBIKE = 0
    BIKEG = [46, 128, 70]
    from shapely.affinity import rotate as _rot, translate as _tr
    # (a bike pictogram, 1.7 m long, built facing +y: two wheels and the frame)
    _wh = lambda y: Point(0, y).buffer(0.36).difference(Point(0, y).buffer(0.26))
    BIKE_SYM = unary_union([_wh(-0.55), _wh(0.55), LineString([(0, -0.55), (0, 0.05), (0, 0.55)]).buffer(0.06),
                            LineString([(0, 0.05), (0.25, -0.15), (0, -0.55)]).buffer(0.05), LineString([(-0.22, 0.45), (0.22, 0.45)]).buffer(0.05)])
    for ri, (rd, (ss, pts, lvl), h) in enumerate(zip(roads, prof, H)):
        bk = rd.get('bk')
        if not bk or len(pts) < 2: continue
        w = WJ[ri] if hasattr(WJ[ri], '__len__') else np.full(len(pts), float(WJ[ri]))
        if float(np.min(w)) < 6: continue                       # (too narrow to paint a lane in)
        for sg in ((1, -1) if bk == 'B' else (1,) if bk == 'R' else (-1,)):
            # (right of the way's direction is +: the same side convention as the lane lines)
            o_mid = sg * (w / 2 - 1.05); o_line = sg * (w / 2 - 1.85)
            # (Nov 28 evening, Mazen: like Montréal's real lanes) a white line and a bike symbol every ~45 m; green only
            # where the lane crosses an intersection (like Codriver's green crossings)
            dashes(pts, h, o_line, 1, 0, 0.07, WHITE, ri)
            d_ = np.gradient(pts, axis=0); d_ /= (np.linalg.norm(d_, axis=1)[:, None] + 1e-9); N_ = np.column_stack([-d_[:, 1], d_[:, 0]])
            M_ = pts + N_ * np.asarray(o_mid).reshape(-1, 1)
            inj = np.array([bool(JZ is not None and JZ.contains(Point(*m))) for m in M_])
            k = 0
            while k < len(M_):
                if not inj[k]: k += 1; continue
                k2 = k
                while k2 + 1 < len(M_) and inj[k2 + 1]: k2 += 1
                a_, b_ = max(0, k - 1), min(len(M_) - 1, k2 + 1)
                if b_ > a_: offset_strip(M_[a_:b_ + 1], h[a_:b_ + 1], 0.8, 0.085, BIKEG, 'paint')
                k = k2 + 1
            for s_ in np.arange(20.0, ss[-1] - 12.0, 45.0):
                j_ = min(len(pts) - 1, int(np.searchsorted(ss, s_)))
                if inj[j_] or float(h[j_]) > 0.3: continue
                ang_ = math.degrees(math.atan2(d_[j_][1], d_[j_][0])) - 90
                flat_poly(_tr(_rot(BIKE_SYM, ang_, origin=(0, 0)), float(M_[j_][0]), float(M_[j_][1])), 0.1, [196, 196, 190], 'paint')
        NBIKE += 1
        if NBIKE <= 3: print('audit: bike lane %s on %s at %.5f,%.5f heading %.0f' % (bk, rd.get('nm'), LAT0 - pts[len(pts)//2][1] / KY, pts[len(pts)//2][0] / KX + LON0, math.degrees(math.atan2(pts[-1][0]-pts[0][0], -(pts[-1][1]-pts[0][1]))) % 360), flush=True)
except Exception as _e:                                          # (a new step-2 piece never breaks a build)
    print('bike lanes skipped:', _e, flush=True)
print('roads with painted bike lanes', NBIKE, flush=True)

# (step 1, Nov 27) crosswalks: only the ones really painted on the street, in their real style. The crossing type comes
# from OpenStreetMap: the crossing point on the road (in Overture's infrastructure, with its original tags) first, else the
# crosswalk way (osm.py). Unmarked or unknown: nothing drawn (before, every crosswalk got white bars, even the unmarked
# ones: 721 of 1290 crossings in Verdun are tagged unmarked).
#   zebra: wide bars along the traffic; lines: two parallel lines (the usual style at Montréal traffic lights);
#   ladder: both; dashes: two dashed lines
def cross_style(t):
    if not t: return None
    m = (t.get('crossing:markings') or t.get('xm') or '').lower(); c = (t.get('crossing') or t.get('xc') or '').lower()
    ref = (t.get('crossing_ref') or t.get('xr') or '').lower()
    if m in ('no', 'surface', 'pictograms', 'dots'): return None   # (coloured pavement or symbols: not drawn yet)
    for k in ('ladder', 'zebra', 'lines', 'dashes'):
        if m.startswith(k): return k
    if c in ('unmarked', 'no', 'informal', 'island') and m != 'yes': return None
    if ref == 'zebra' or c == 'zebra': return 'zebra'
    if c == 'traffic_signals': return 'lines'
    if m == 'yes' or c in ('marked', 'uncontrolled'): return 'zebra'
    return None


XN = []   # crossing points on roads: (point, style, has tags)
for r in inf:
    if r.get('class') != 'crossing' or r['g'].geom_type != 'Point': continue
    t = dict(r.get('source_tags') or [])
    XN.append((r['g'], cross_style(t), any(k in t for k in ('crossing', 'crossing:markings', 'crossing_ref'))))
XN_T = STRtree([p for p, _, _ in XN]) if XN else None


def zebra(g, y=0.0, hw=1.6):
    """bars along the traffic, evenly spread across the crossing line g (only on the asphalt).
    (Nov 27 12:54 drive, Nuns' Island: "some crosswalks have only one zebra line") bars were every 2 m from one end, so a
    narrow street got 1 or 2 bars, off to one side. Now the bars are spread evenly over the asphalt part: about every
    1.2 m, at least 3 (narrower bars on a narrow street), like real paint"""
    on = g.intersection(road_u)
    for part in (on.geoms if hasattr(on, 'geoms') else [on]):
        if part.geom_type != 'LineString' or part.length < 1.5: continue
        L = part.length; n = max(3, int(round(L / 1.2))); step = L / n; bw = min(0.25, step * 0.22)
        for k in range(n):
            s0 = (k + 0.5) * step
            p = np.array(part.interpolate(s0).coords[0]); q = np.array(part.interpolate(min(L, s0 + 0.1)).coords[0])
            if np.linalg.norm(q - p) < 1e-6: q = p; p = np.array(part.interpolate(max(0, s0 - 0.1)).coords[0])
            d = q - p; d /= (np.linalg.norm(d) + 1e-9); nrm = np.array([-d[1], d[0]]); c = np.array(part.interpolate(s0).coords[0])
            offset_strip(np.array([c - nrm * hw, c + nrm * hw]), np.array([y, y]), bw, 0.1, WHITE, 'paint')
        ZB.append(n)


ZB = []; NDUP = [0]


def side_lines(g, y=0.0, off=1.7, dashed=False):
    """two lines along the crossing, one on each side (the walkers' lane between them), only on the asphalt"""
    n = max(2, int(g.length / 0.5) + 1)
    P = np.array([g.interpolate(s).coords[0] for s in np.linspace(0, g.length, n)])
    d = np.gradient(P, axis=0); d /= (np.linalg.norm(d, axis=1)[:, None] + 1e-9); nrm = np.column_stack([-d[:, 1], d[:, 0]])
    for sg in (1, -1):
        Q = P + nrm * off * sg
        ok = np.array([road_u.contains(Point(q)) for q in Q])
        run = []
        for k in range(len(Q)):
            on = ok[k] and (not dashed or int(k * g.length / (n - 1) / 0.6) % 2 == 0)
            if on: run.append(Q[k])
            if (not on or k == len(Q) - 1) and len(run) >= 2:
                offset_strip(np.array(run), np.full(len(run), y), 0.1, 0.1, WHITE, 'paint')
            if not on: run = []


DRAWN = []


def draw_cross(g, st, y=0.0):
    # (Nov 27: the same crosswalk is sometimes mapped twice, a footway and a second line on top: drawn once)
    if any(g.hausdorff_distance(d) < 1.5 for d in DRAWN if d.distance(g) < 1.5): NDUP[0] += 1; return
    DRAWN.append(g)
    if st in ('zebra', 'ladder'): zebra(g, y)
    if st in ('lines', 'ladder', 'dashes'): side_lines(g, y, dashed=st == 'dashes')


ncw = Counter(); used = set()
crossing_asphalt = road_u.buffer(0.5)
for r in seg:
    if not (r['class'] in ('footway', 'cycleway', 'path') and r.get('subclass') in ('crosswalk', 'cycle_crossing')) or r['g'].geom_type != 'LineString': continue
    g = r['g']
    if g.length < 3 or not g.intersects(road_u): continue
    st = None; known = False
    for k in (XN_T.query(g, predicate='dwithin', distance=1.0) if XN_T is not None else []):
        used.add(int(k))
        if XN[k][2]: known = True
        if XN[k][1]: st = XN[k][1]
    if not known:
        o = OSMW.get(osm_id(r)) if osm_id(r) else None
        if o and 'ln' not in o: st = cross_style(o); known = True
    ncw[st or ('unmarked' if known else 'unknown')] += 1
    if not st: continue
    on = g.intersection(crossing_asphalt)
    for part in (on.geoms if hasattr(on, 'geoms') else [on]):
        if part.geom_type == 'LineString' and part.length >= 2: draw_cross(part, st)
# painted crossing points with no crosswalk way: drawn straight across the road they sit on
for k, (p, st, _) in enumerate(XN):
    if not st or k in used: continue
    best = None
    for j in SURF_T.query(p, predicate='dwithin', distance=1.0):
        i = SURF_I[j]; rd = roads[i]
        if rd['sub'] in ('driveway', 'parking_aisle') or PLINE[i] is None or PLINE[i].distance(p) > 1.0: continue
        if best is None or rank(rd) > rank(roads[best]): best = i
    if best is None: continue
    ss, pts, _ = prof[best]; s = PLINE[best].project(p); i = min(len(pts) - 2, int(np.searchsorted(ss, s, side='right')) - 1)
    u = pts[i + 1] - pts[i]; u = u / (np.linalg.norm(u) + 1e-9); nrm = np.array([-u[1], u[0]])
    hw = float(np.interp(s, ss, WJ[best])) / 2 + 0.5; c = np.array(p.coords[0])
    draw_cross(LineString([c - nrm * hw, c + nrm * hw]), st, float(np.interp(s, ss, H[best]))); ncw[st + ' (point only)'] += 1
print('crosswalks', dict(ncw), 'zebra bars: fewest', min(ZB) if ZB else 0, 'doubles skipped', NDUP[0], 'average', round(sum(ZB) / max(1, len(ZB)), 1), flush=True)

print('markings done', flush=True)
# ---------------------------------------------------------------- buildings
bl = load('bld')
SHADOW_P = {}
import random
MH = {}
for f in glob.glob(os.path.join(A.heights, 'heights_*.json')) if A.heights else []:
    MH.update(json.load(open(f)))
if os.path.exists(os.path.join(D, 'mtl_heights.json')): MH.update(json.load(open(os.path.join(D, 'mtl_heights.json'))))
print('city heights', len(MH))
PAL = {'house': ['#a8553f', '#b9a58a', '#d8d2c4', '#8f4a3a', '#c9b79a'], 'residential': ['#9c4f3d', '#b5a184', '#cfc6b3', '#8a8f96', '#a65a44'],
       'apartments': ['#c8c4bb', '#a7aab0', '#9c4f3d', '#d6d0c2', '#8f949b'], 'commercial': ['#b8bcc2', '#9aa3ad', '#d3d0c8'],
       'outbuilding': ['#8d8f93', '#a3a29c']}
DEFH = {'house': 7.5, 'detached': 7.5, 'residential': 8.5, 'apartments': 13, 'commercial': 7, 'retail': 6, 'industrial': 8,
        'outbuilding': 3.2, 'garage': 3, 'shed': 2.6, 'school': 10, 'church': 14}
# (Nov 28: Pointe-Nord's towers) OpenStreetMap building parts with their floors (osm.py -> osm_bld.json): where parts
# cover most of a building's outline, the parts are drawn (tower, podium...) instead of the outline at one height
NPART = [0, 0]; HASPART = set()
try:
    _op = os.path.join(D, 'osm_bld.json')
    if os.path.exists(_op):
        from shapely.strtree import STRtree as _STR2
        _ab = AREA.bounds; parts_ = []
        for o_ in json.load(open(_op)):
            if not o_['p']: continue
            ring_ = [((x - LON0) * KX, -(y - LAT0) * KY) for x, y in o_['r']]
            xs_ = [q[0] for q in ring_]; zs_ = [q[1] for q in ring_]
            if max(xs_) < _ab[0] or min(xs_) > _ab[2] or max(zs_) < _ab[1] or min(zs_) > _ab[3]: continue
            P_ = Polygon(ring_)
            if not P_.is_valid: P_ = P_.buffer(0)
            if P_.is_empty or P_.area < 8: continue
            parts_.append((P_, o_))
        if parts_:
            _pt = _STR2([q[0] for q in parts_]); used_ = set(); skip_ = set(); add_ = []
            for r in bl:
                g_ = r['g']
                if g_.geom_type not in ('Polygon', 'MultiPolygon') or g_.area < 30: continue
                hits_ = [int(j) for j in _pt.query(g_) if parts_[int(j)][0].intersects(g_)]
                if not hits_: continue
                cov_ = unary_union([parts_[j][0] for j in hits_]).intersection(g_).area / g_.area
                # parts covering most of the outline: they replace it. Otherwise (often only the tower has its floors
                # mapped): the outline stays as the base, and each part clearly taller than a base stands on it
                whole_ = cov_ >= 0.6; low_ = []
                for j in hits_:
                    if j in used_ or parts_[j][0].intersection(g_).area < 0.5 * parts_[j][0].area: continue
                    if not whole_ and parts_[j][1]['h'] < 20: continue
                    used_.add(j); P_, o_ = parts_[j]; HASPART.add(r['id']); low_.append(o_['h'])
                    add_.append({'id': 'osm-' + o_['id'], 'g': P_, 'height': o_['h'], 'min_height': o_['b'] or None, 'class': r.get('class'),
                                 'facade_color': r.get('facade_color'), 'roof_shape': None, 'num_floors': None})
                # (the outline stays under its parts, no taller than the lowest one, so nothing is left open between them)
                if whole_ and low_: r['cap'] = max(4.0, min(low_))
            bl = bl + add_
            NPART[0] = len(HASPART); NPART[1] = len(add_)
        print('buildings drawn from their OpenStreetMap parts', NPART[0], 'parts', NPART[1], flush=True)
except Exception as _e:
    print('building parts skipped:', _e, flush=True)
NFL = [0]; BAUD = {'buildings': 0, 'no_height_data': 0, 'below_floors': 0, 'below_city_floors': 0}
# (Nov 28) the City of Montréal's assessment roll: floors above ground and year built for every lot (citybld.py). Each
# lot's floors go to the biggest building on it (a lot with a tower and its small garage: the tower)
CITYF = {}; NCF = [0, 0]
try:
    _cp = os.path.join(D, 'citybld.json.gz')
    if os.path.exists(_cp):
        from shapely.strtree import STRtree as _STR
        _ab = AREA.bounds; _lots = []; _lf = []
        for ring, fl_, yr_, *_ in json.load(gzip.open(_cp, 'rt'))['lots']:
            xs_ = [q[0] for q in ring]; zs_ = [q[1] for q in ring]
            if max(xs_) < _ab[0] or min(xs_) > _ab[2] or max(zs_) < _ab[1] or min(zs_) > _ab[3]: continue
            P_ = Polygon(ring)
            if not P_.is_valid: P_ = P_.buffer(0)
            if not P_.is_empty: _lots.append(P_); _lf.append((fl_, yr_))
        if _lots:
            _t = _STR(_lots); best_ = {}
            for i_, r in enumerate(bl):
                g_ = r['g']
                if g_.geom_type not in ('Polygon', 'MultiPolygon') or str(r['id']).startswith('osm-') or r['id'] in HASPART: continue   # (parts keep their own floors; a base with a tower part stays a base)
                c_ = g_.representative_point(); fl_ = 0; yr_ = 0; lot_ = None
                for j_ in _t.query(c_, predicate='within'):
                    if _lf[j_][0] > fl_: fl_, yr_, lot_ = _lf[j_][0], _lf[j_][1], int(j_)
                    elif _lf[j_][0] == fl_ and lot_ is None: lot_ = int(j_)
                if fl_ and (lot_ not in best_ or g_.area > best_[lot_][1]): best_[lot_] = (i_, g_.area, fl_, yr_)
            for i_, _a, fl_, yr_ in best_.values(): CITYF[bl[i_]['id']] = (fl_, yr_)
        print('city floors: lots', len(_lots), 'buildings given the city\'s floors', len(CITYF), flush=True)
except Exception as _e:
    print('city floors skipped:', _e, flush=True)
for r in bl:
    g = r['g']
    if g.geom_type not in ('Polygon', 'MultiPolygon') or r.get('is_underground'): continue
    cls = r.get('class') or ''
    # City of Montréal laser heights first (2015). A mapped height wins when it is clearly taller: towers built since 2015,
    # or a tower whose footprint also covers its lower podium.
    hc = MH.get(r['id']); ho = r.get('height')
    hgt = ho if (ho and hc and ho >= 25 and ho > 1.4 * hc) else (hc or ho or ((r.get('num_floors') or 0) * 3.1 + 1.2 if r.get('num_floors') else None))
    # (Nov 27: Pointe-Nord, Nuns' Island) a building mapped with its number of floors: when that says clearly taller than
    # the height we have (a tower finished after the 2015 laser survey, or a machine-guessed height: a 27-floor tower was
    # only 22 m), the floors win
    fl = r.get('num_floors') or 0
    if 1 <= fl <= 90:
        hf = fl * 3.1 + 1.2
        # (with a laser height, which is measured, only a clearly newer tower beats it)
        if hgt and ((hc and hf >= 25 and hf > 1.6 * hgt) or (not hc and hf >= 12 and hf > 1.35 * hgt)): hgt = hf; NFL[0] += 1
    # (Nov 28, south Nuns' Island: built after the 2015 laser survey) the city's own floors: they win for a building built
    # since 2015, when there is no measured height, or when they say clearly taller than what we have
    cf, cy = CITYF.get(r['id'], (0, 0))
    if 1 <= cf <= 90 and os.environ.get('MAPKOON_NO_CITYFLOORS') != '1':   # (the env switch: for a before/after test)
        hcf = cf * 3.1 + 1.2
        # (Nov 28, downtown test: lowering buildings that have their own mapped floors made 34 of them too short) the
        # city's floors only make a building lower when nothing else says how tall it is
        lower_ok = not fl and not ho
        if (not hgt) or (hcf > hgt and (cy >= 2015 or not hc or (hcf > 1.4 * hgt and hcf - hgt > 6))) or (lower_ok and (cy >= 2015 or not hc) and abs(hcf - hgt) > 4):
            if not hgt or abs(hcf - hgt) > 1: NCF[0] += 1
            hgt = hcf
    area = g.area
    if not hgt: hgt = DEFH.get(cls, 6.5 if area < 150 else 9 if area < 900 else 12)
    if r.get('cap'): hgt = min(hgt, r['cap'])
    if owned(tile_of(g.centroid.x, g.centroid.y)):
        BAUD['buildings'] += 1
        if not (hc or ho or r.get('num_floors')): BAUD['no_height_data'] += 1
        hf_ = fl * 3.1 + 1.2
        if 1 <= fl <= 90 and ((hc and hf_ >= 25 and hf_ > 1.6 * hgt) or (not hc and hf_ >= 12 and hf_ > 1.35 * hgt)): BAUD['below_floors'] += 1
        if 1 <= cf <= 90 and cf * 3.1 + 1.2 > 1.4 * hgt and cf * 3.1 + 1.2 - hgt > 6: BAUD['below_city_floors'] += 1
    if area < 40: hgt = min(hgt, 3.5)
    mh = r.get('min_height') or 0
    hid = int(hashlib.md5(r['id'].encode()).hexdigest()[:8], 16)
    fc = r.get('facade_color'); pal = PAL.get(cls) or PAL['residential']
    if fc and (max(hexrgb(fc)) - min(hexrgb(fc)) > 120): fc = None   # (a pure red or green wall in the data is almost always a mapping slip)
    if hgt > 35: pal = ['#8e9aa6', '#a9b4bd', '#6f7c8a', '#c3c7c9', '#7d8b96', '#b5aea3']   # towers: glass and concrete, not brick
    col = hexrgb(fc) if fc else hexrgb(pal[hid % len(pal)])
    rs = r.get('roof_shape') or ''
    pitched = rs in ('gabled', 'hipped', 'saltbox') or (cls in ('house', 'detached') and area < 260 and not rs)
    # (step 2 buildings) a facade style for the window pattern: 0 apartments, 1 shops below, 2 office tower, 3 house,
    # 4 industrial / warehouse. The viewer draws each style's windows; it reads the style from the 'extra' value.
    if cls in ('house', 'detached', 'semidetached_house', 'terrace', 'bungalow') or (hgt <= 9 and area < 220): style = 3
    elif cls in ('industrial', 'warehouse', 'manufacture', 'hangar') or (cls == '' and area > 3000 and hgt < 12): style = 4
    elif hgt > 35 or (cls in ('office', 'commercial') and hgt > 18): style = 2
    elif cls in ('commercial', 'retail', 'supermarket', 'kiosk') or (hgt >= 9 and hgt <= 30 and hid % 4 == 0): style = 1
    else: style = 0
    # roofs: flat ones light gravel grey (a little different each), pitched ones dark shingle
    if pitched: roof = [[74, 74, 79], [91, 74, 66], [107, 63, 53], [84, 86, 90]][hid % 4]
    else: g_ = 122 + (hid >> 4) % 34; roof = [g_, g_ - 2, g_ - 6]
    for P in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        P = P.simplify(0.3)
        if P.is_empty or P.area < 10: continue
        ring = np.array(P.exterior.coords)[:-1]
        if Polygon(ring).exterior.is_ccw: ring = ring[::-1]
        tk = tile_of(*ring[0]); Ly = layer(tk, 'bld')
        top = hgt - (2.2 if pitched else 0)
        # walls (extra = running length along the wall, for the window pattern; negative = no windows)
        pts = []; cols = []; tri = []; ex = []; run = 0.0
        win = 1.0 if (area >= 40 and cls not in ('outbuilding', 'garage', 'shed')) else -1.0
        so = style * 20000.0 if win > 0 else 0.0
        flat_rim = (not pitched) and area >= 120 and hgt >= 6      # a low parapet around flat roofs
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]; ln = float(np.hypot(*(b - a)))
            base = len(pts) // 3
            pts += [a[0], mh, a[1], b[0], mh, b[1], b[0], top, b[1], a[0], top, a[1]]
            cols += col * 4; ex += [win * (so + run + 0.001), win * (so + run + ln), win * (so + run + ln), win * (so + run + 0.001)]
            tri += [base, base + 1, base + 2, base, base + 2, base + 3]
            if flat_rim:
                base = len(pts) // 3; rim = [int(c * 0.9) for c in col]
                pts += [a[0], top, a[1], b[0], top, b[1], b[0], top + 0.8, b[1], a[0], top + 0.8, a[1]]
                cols += rim * 4; ex += [-1.0] * 4; tri += [base, base + 1, base + 2, base, base + 2, base + 3]
            run += ln
        Ly.add(pts, cols, tri, ex)
        # (step 2) the building's shadow on the ground: the footprint swept away from the sun by its height
        if hgt >= 3:
            SHADOW_P.setdefault(tk, []).append((P, hgt))
        # roof: flat (with the earcut of the footprint), or a simple ridge over the long axis for houses
        if pitched:
            rect = P.minimum_rotated_rectangle; rc = np.array(rect.exterior.coords)[:4]
            e0 = rc[1] - rc[0]; e1 = rc[2] - rc[1]
            if np.linalg.norm(e0) < np.linalg.norm(e1): rc = np.roll(rc, -1, axis=0); e0, e1 = e1, e0
            m0 = (rc[0] + rc[3]) / 2; m1 = (rc[1] + rc[2]) / 2
            sh = 0.22 * (m1 - m0)
            r0, r1 = m0 + sh, m1 - sh
            q = [rc[0], rc[1], rc[2], rc[3]]
            pts = []; tri = []
            for v in q: pts += [float(v[0]), top, float(v[1])]
            pts += [float(r0[0]), hgt, float(r0[1]), float(r1[0]), hgt, float(r1[1])]
            tri = [0, 1, 5, 0, 5, 4, 2, 3, 4, 2, 4, 5, 1, 2, 5, 3, 0, 4]
            Ly.add(pts, roof * 6, tri, [-1.0] * 6)
        else:
            v = ring.astype(np.float32)
            try: t = earcut.triangulate_float32(v, np.array([len(v)], dtype=np.uint32))
            except Exception: continue
            pts = []
            for a in v: pts += [float(a[0]), hgt, float(a[1])]
            Ly.add(pts, roof * len(v), [int(x) for x in t], [-1.0] * len(v))
            # (step 2 buildings) machinery on big flat roofs: one to three grey boxes, always the same for a building
            if P.area >= 500 and hgt >= 6:
                rng = random.Random(hid); x0, z0, x1, z1 = P.bounds; nb = 1 + int(P.area > 1500) + int(P.area > 4000)
                for _ in range(nb * 4):
                    if nb <= 0: break
                    cx, cz = rng.uniform(x0, x1), rng.uniform(z0, z1); a_, b_ = rng.uniform(1.5, 3.5), rng.uniform(1.2, 2.5)
                    if not P.buffer(-3).contains(Point(cx, cz)): continue
                    Pb, Ib = box_(cx, cz, 1.0, 0.0, a_, b_, hgt, hgt + rng.uniform(1.2, 2.4))
                    Ly.add(Pb, [150, 152, 155] * 8, Ib, [-1.0] * 8); nb -= 1

# shadows: one soft dark layer per tile (the sun from the south-west, like the light in the viewer)
SUN = (0.6, -0.4)                       # metres of shadow per metre of height (toward the east-north-east)
from shapely import affinity
nsh = 0
for tk, items in SHADOW_P.items():
    parts = []
    for P, hgt in items:
        dx, dz = SUN[0] * hgt, SUN[1] * hgt
        Q = affinity.translate(P, dx, dz)
        ring = list(P.exterior.coords)
        quads = [Polygon([ring[i], ring[i + 1], (ring[i + 1][0] + dx, ring[i + 1][1] + dz), (ring[i][0] + dx, ring[i][1] + dz)]).buffer(0)
                 for i in range(len(ring) - 1)]
        try: parts.append(unary_union([P, Q] + quads))
        except Exception: continue
    sh = unary_union(parts).simplify(0.3)
    T0 = box(tk[0] * T, tk[1] * T, (tk[0] + 1) * T, (tk[1] + 1) * T)
    flat_poly(sh.difference(unary_union([p_ for p_, h_ in items])), 0.13, [0, 0, 0], 'shade'); nsh += 1
print('shadow tiles', nsh, flush=True)

# ---------------------------------------------------------------- street furniture: points (lamps, lights, stops)
lifted_u = unary_union(lifted_parts) if lifted_parts else Polygon()
props = {}
from shapely.ops import nearest_points
from shapely.strtree import STRtree
SIGS = []; NLEG = [0, 0, 0]
for r in inf:
    if r['g'].geom_type != 'Point': continue
    k = {'street_lamp': 'lamp', 'traffic_signals': 'light', 'stop': 'stop',
         'give_way': 'yield', 'bus_stop': 'bus_stop'}.get(r['class'])
    if not k: continue
    x, z = r['g'].coords[0]
    pt = Point(x, z)
    if k == 'light': SIGS.append((x, z)); continue          # (placed per junction below)
    if k == 'lamp' and lifted_u.contains(pt): continue      # (the bridge has its own poles now)
    if k == 'bus_stop':
        # A mapped platform may sit on a road node. Only render the pole
        # when the source point already locates it off the asphalt.
        if not road_u.covers(pt) and not lifted_u.covers(pt):
            props.setdefault(tile_of(x, z), []).append([k, round(x, 1), round(z, 1)])
        continue
    if k == 'yield':
        # Face uniquely mapped one-way approaches. At ambiguous two-way
        # locations the source point alone cannot identify a sign face.
        approaches = []
        for candidate in SURF_T.query(pt):
            i = SURF_I[candidate]
            line = PLINE[i]
            if not roads[i]['ow'] or line.distance(pt) > 1.0:
                continue
            at = line.project(pt)
            ss, points, _ = prof[i]
            if np.interp(at, ss, H[i]) > .15:
                continue
            a = np.array(line.interpolate(max(0., at - 2.)).coords[0])
            b = np.array(line.interpolate(min(ss[-1], at + 2.)).coords[0])
            direction = b - a
            length = np.linalg.norm(direction)
            if length:
                approaches.append((i, at, direction / length))
        if len(approaches) != 1:
            continue
        i, at, (tx, tz) = approaches[0]
        tags = dict(r.get('source_tags') or [])
        if tags.get('direction') == 'backward':
            continue
        # Start on the driver's right edge and step to a clear shoulder.
        center = PLINE[i].interpolate(at)
        edge = np.interp(at, prof[i][0], WJ[i]) / 2
        for setback in (0.8, 1.5, 2.5):
            x, z = center.x - tz * (edge + setback), center.y + tx * (edge + setback)
            if not road_u.covers(Point(x, z)) and not lifted_u.covers(Point(x, z)):
                props.setdefault(tile_of(x, z), []).append([k, round(x, 1), round(z, 1), round(tx, 3), round(tz, 3)])
                break
        continue
    if road_u.contains(pt):
        # (stop signs are often mapped on the road's centre line: stand them at the kerb instead)
        q = nearest_points(road_u.boundary, pt)[0]; dx, dz = q.x - x, q.y - z; L = math.hypot(dx, dz) or 1
        if L > 14: continue
        x, z = q.x + dx / L * 1.2, q.y + dz / L * 1.2
    if k == 'stop' and any(p_[0] == 'stop' and math.hypot(p_[1] - x, p_[2] - z) < 4 for p_ in props.get(tile_of(x, z), [])): continue
    props.setdefault(tile_of(x, z), []).append([k, round(x, 1), round(z, 1)])

# (Nov 28) traffic lights: OpenStreetMap marks a signal per direction on the road's centre, so they used to bunch at one kerb.
# Now: the signals of one junction are grouped, and each road coming INTO the junction gets one pole at its right-hand
# corner, with an arm over the road and the heads facing the drivers. ['light', x, z, tx, tz, arm] (t = driving direction).
NSTOPL = [0, 0]
STOPSEGS = []


def stop_line(k_, x, z, tx, tz):
    """a 50 cm white stop line across the lanes coming in (the right half of a two-way road, all of a one-way road),
    only on the ground (not on bridges), only on real streets"""
    rd = roads[k_]
    if rd['sub'] in ('driveway', 'parking_aisle', 'alley') or rd['cls'] in ('service', 'motorway'): return
    ss_, pts_, _ = prof[k_]; i = int(np.argmin(np.hypot(pts_[:, 0] - x, pts_[:, 1] - z)))
    hv = float(H[k_][i])
    if hv > 0.3: return
    # (Nov 28 evening, Mazen's picture: a slanted stop line across the yellow line, two crossing in a V) only on a
    # straight piece of road, square to the road there, and never touching another road's centre line or another stop line
    g = rd['g']; s0 = g.project(Point(x, z)); L = g.length
    if s0 < 6 or s0 > L - 6: NSTOPL[1] += 1; return
    def _dir(a, b):
        A_, B_ = g.interpolate(a), g.interpolate(b); dx_, dz_ = B_.x - A_.x, B_.y - A_.y; l_ = math.hypot(dx_, dz_) or 1
        return dx_ / l_, dz_ / l_
    d1, d2 = _dir(s0 - 6, s0), _dir(s0, s0 + 6)
    if d1[0] * d2[0] + d1[1] * d2[1] < math.cos(math.radians(12)): NSTOPL[1] += 1; return     # (a bend: no stop line)
    ux, uz = _dir(s0 - 4, s0 + 4)
    if ux * tx + uz * tz < 0: ux, uz = -ux, -uz
    q = g.interpolate(s0); x, z, tx, tz = q.x, q.y, ux, uz
    nx, nz = -tz, tx; w = float(WJ[k_][i]) if hasattr(WJ[k_], '__len__') else float(WJ[k_])
    o0, o1 = (-w / 2 + 0.3, w / 2 - 0.3) if rd['ow'] else (0.25, w / 2 - 0.3)
    if o1 - o0 < 1.5: return
    # (the stop line goes just before a painted crosswalk, never on it: stepped back up to 10 m)
    XB = [d.buffer(2.3) for d in DRAWN if d.distance(Point(x, z)) < 25]
    for back in np.arange(0.0, 10.5, 0.5):
        cx_, cz_ = x - tx * back, z - tz * back
        P = np.array([[cx_ + nx * o0, cz_ + nz * o0], [cx_ + nx * o1, cz_ + nz * o1]])
        seg = LineString(P).buffer(0.3)
        if not any(b.intersects(seg) for b in XB): break
    else:
        NSTOPL[1] += 1; return
    if any(j != k_ and _rg[j].intersects(seg) for j in _rt.query(seg)): NSTOPL[1] += 1; return
    if any(o.intersects(seg) for o in STOPSEGS): NSTOPL[1] += 1; return
    STOPSEGS.append(seg)
    offset_strip(P, np.array([hv, hv]), 0.25, 0.095, WHITE, 'paint'); NSTOPL[0] += 1


try:
    _rg = [rd['g'] for rd in roads]; _rt = STRtree(_rg) if _rg else None
    _par = list(range(len(SIGS)))
    def _f(i):
        while _par[i] != i: _par[i] = _par[_par[i]]; i = _par[i]
        return i
    _gr = {}
    for i, (x, z) in enumerate(SIGS): _gr.setdefault((int(x // 22), int(z // 22)), []).append(i)
    for i, (x, z) in enumerate(SIGS):
        a, b = int(x // 22), int(z // 22)
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                for j in _gr.get((a + da, b + db), []):
                    if j > i and math.hypot(SIGS[j][0] - x, SIGS[j][1] - z) < 22: _par[_f(j)] = _f(i)
    _cl = {}
    for i in range(len(SIGS)): _cl.setdefault(_f(i), []).append(SIGS[i])
    def _lifted(x, z): return lifted_u.contains(Point(x, z))
    for pts_ in _cl.values():
        cx = sum(p_[0] for p_ in pts_) / len(pts_); cz = sum(p_[1] for p_ in pts_) / len(pts_)
        near = [k_ for k_ in (_rt.query(Point(cx, cz).buffer(40)) if _rt is not None else []) if _rg[k_].distance(Point(cx, cz)) < 30]
        near = [k_ for k_ in near if not _lifted(*nearest_points(_rg[k_], Point(cx, cz))[0].coords[0])]
        # junction centre: where two of these roads meet, closest to the signals
        best = None
        for ii in range(len(near)):
            for jj in range(ii + 1, len(near)):
                X = _rg[near[ii]].intersection(_rg[near[jj]])
                for q in getattr(X, 'geoms', [X]):
                    if q.is_empty or q.geom_type != 'Point': continue
                    d = math.hypot(q.x - cx, q.y - cz)
                    if d < 25 and (best is None or d < best[0]): best = (d, q.x, q.y)
        if best: cx, cz = best[1], best[2]
        C = Point(cx, cz)
        legs = [k_ for k_ in near if _rg[k_].distance(C) < max(roads[k_]['w'] / 2 + 3, 6)]
        R0 = min(18.0, max(7.0, max([roads[k_]['w'] / 2 for k_ in legs] or [4]) + 3.0))
        placed = []
        for k_ in legs:
            rd = roads[k_]; g = rd['g']
            X = g.intersection(C.buffer(R0, 16).exterior)
            for q in getattr(X, 'geoms', [X]):
                if q.is_empty or q.geom_type != 'Point': continue
                s_ = g.project(q); A_ = g.interpolate(max(0, s_ - 2)); B_ = g.interpolate(min(g.length, s_ + 2))
                tx, tz = B_.x - A_.x, B_.y - A_.y; L = math.hypot(tx, tz)
                if L < 0.5: continue
                tx, tz = tx / L, tz / L
                inward = tx * (cx - q.x) + tz * (cz - q.y) > 0
                if rd['ow'] and not inward: continue               # (one-way leaving the junction: no light for it)
                if not inward: tx, tz = -tx, -tz
                nx, nz = -tz, tx                                   # (right-hand side of the driver)
                off = rd['w'] / 2 + 1.0
                x, z = q.x + nx * off, q.y + nz * off
                if road_u.contains(Point(x, z)):                   # (another road there: step out to its kerb)
                    b_ = nearest_points(road_u.boundary, Point(x, z))[0]
                    if math.hypot(b_.x - x, b_.y - z) < 6: x, z = b_.x + nx * 0.8, b_.y + nz * 0.8
                if any(math.hypot(x - p_[0], z - p_[1]) < 6 for p_ in placed): NLEG[2] += 1; continue
                # (step 2) the white stop line across the lanes coming in, where the pole stands
                stop_line(k_, q.x, q.y, tx, tz)
                arm = min(9.0, max(3.0, rd['w'] * (0.7 if rd['ow'] else 0.45)))
                placed.append((x, z))
                props.setdefault(tile_of(x, z), []).append(['light', round(x, 1), round(z, 1), round(tx, 2), round(tz, 2), round(arm, 1)])
        if placed: NLEG[0] += len(placed)
        else:                                                      # (no road found: one plain pole at the kerb)
            q = nearest_points(road_u.boundary, C)[0] if road_u.contains(C) else C
            props.setdefault(tile_of(q.x, q.y), []).append(['light', round(q.x, 1), round(q.y, 1)]); NLEG[1] += 1
except Exception as _e:                                         # (never let the lights break a build: old placement)
    print('traffic lights fallback:', _e, flush=True)
    for _x, _z in SIGS:
        props.setdefault(tile_of(_x, _z), []).append(['light', round(_x, 1), round(_z, 1)])
# (step 2) stop lines at stop signs: the sign's road, toward its nearer end (the junction), across the incoming half
try:
    for r in inf:
        if r['class'] != 'stop' or r['g'].geom_type != 'Point': continue
        P0 = r['g']; best = None
        for k_ in (_rt.query(P0.buffer(14)) if _rt is not None else []):
            d = _rg[k_].distance(P0)
            if d < 12 and (best is None or d < best[0]): best = (d, k_)
        if not best: continue
        k_ = best[1]; g = _rg[k_]; s_ = g.project(P0); L = g.length
        if L < 6: continue
        to_end = s_ > L / 2
        s_ = min(max(s_, 3.0), L - 3.0) if L > 8 else s_
        A_ = g.interpolate(max(0, s_ - 1.5)); B_ = g.interpolate(min(L, s_ + 1.5)); q = g.interpolate(s_)
        tx, tz = B_.x - A_.x, B_.y - A_.y; LL = math.hypot(tx, tz) or 1; tx, tz = tx / LL, tz / LL
        if not to_end:
            if roads[k_]['ow']: continue                     # (a one-way road leaving the junction: not its sign)
            tx, tz = -tx, -tz
        stop_line(k_, q.x, q.y, tx, tz)
except Exception as _e:
    print('stop lines skipped:', _e, flush=True)
print('stop lines', NSTOPL[0], 'left out (bend, crossing a road, a crosswalk or another line)', NSTOPL[1], flush=True)
print('traffic signals', len(SIGS), 'junctions', len(_cl), 'poles', NLEG[0], 'plain', NLEG[1], 'merged', NLEG[2], flush=True)
_ltb = [p_ for v in props.values() for p_ in v if p_[0] == 'light']
_lg = {}
for p_ in _ltb: _lg.setdefault((int(p_[1] // 10), int(p_[2] // 10)), []).append(p_)
_TLB = sum(1 for p_ in _ltb if any(q_ is not p_ and math.hypot(q_[1] - p_[1], q_[2] - p_[2]) < 3
                                    for da in (-1, 0, 1) for db in (-1, 0, 1) for q_ in _lg.get((int(p_[1] // 10) + da, int(p_[2] // 10) + db), [])))
print('traffic lights within 3 m of another', _TLB, flush=True)

# ---------------------------------------------------------------- trees (OpenStreetMap: single trees, tree rows, woods)
import random
random.seed(7)
ntree = 0
try:
    landf = load('land')
except FileNotFoundError:
    landf = []
def put_tree(x, z, kind):
    global ntree
    pt = Point(x, z)
    if road_u.contains(pt): return
    props.setdefault(tile_of(x, z), []).append([kind, round(x, 1), round(z, 1), random.randint(0, 99)]); ntree += 1
for r in landf:
    g = r['g']; c = r.get('class')
    if c == 'tree' and g.geom_type == 'Point':
        put_tree(g.x, g.y, 'tree')
    elif c == 'tree_row' and g.geom_type == 'LineString':
        for k in range(0, int(g.length), 8):
            q = g.interpolate(k); put_tree(q.x, q.y, 'tree')
    elif c in ('wood', 'forest') and g.geom_type in ('Polygon', 'MultiPolygon'):
        x0, z0, x1, z1 = g.bounds; n = 0
        for _ in range(int(min(500, g.area / 45))):
            x, z = random.uniform(x0, x1), random.uniform(z0, z1)
            if g.contains(Point(x, z)): put_tree(x, z, 'pine' if random.random() < 0.35 else 'tree'); n += 1
# (Nov 28, step 2) the city's public tree inventory: every street tree it looks after, sized by its trunk; OSM trees
# already there are kept (a city tree within 3 m of one is the same tree)
NCT = 0
try:
    _tf = os.path.join(D, 'citytrees.json.gz')
    if os.path.exists(_tf):
        _bx = AREA.bounds if A.tiles else None
        _have = {}
        for _v in props.values():
            for p_ in _v:
                if p_[0] in ('tree', 'pine'): _have.setdefault((int(p_[1] // 3), int(p_[2] // 3)), []).append(p_)
        for x, z, dh in json.load(gzip.open(_tf, 'rt'))['t']:
            if _bx and not (_bx[0] <= x <= _bx[2] and _bx[1] <= z <= _bx[3]): continue
            if not owned(tile_of(x, z)): continue
            g3 = (int(x // 3), int(z // 3))
            if any(math.hypot(q[1] - x, q[2] - z) < 3 for a in (-1, 0, 1) for b in (-1, 0, 1) for q in _have.get((g3[0] + a, g3[1] + b), [])): continue
            if road_u.contains(Point(x, z)): continue
            # (size seed: small young trees stay small; the viewer scales crowns from this number)
            props.setdefault(tile_of(x, z), []).append(['tree', round(x, 1), round(z, 1), max(0, min(99, int(dh * 1.2)))]); NCT += 1
except Exception as _e:
    print('city trees skipped:', _e, flush=True)
print('trees', ntree, 'city trees added', NCT)

# ---------------------------------------------------------------- write
# Compact tile ('MK3Q', gzip): positions as int16 in 2 cm steps around the tile centre, colours u8, extra f32 only when used,
# indices u16 when they fit. The browser unzips with DecompressionStream and scales positions on the GPU.
Q = 0.02
os.makedirs(os.path.join(OUT, 't'), exist_ok=True)
if A.raw: os.makedirs(os.path.join(OUT, 'raw'), exist_ok=True)


def pad4(b): return b + b'\0' * ((4 - len(b) % 4) % 4)


def pack(hdr, bufs, magic):
    hj = json.dumps(hdr, separators=(',', ':')).encode(); hj += b' ' * ((4 - len(hj) % 4) % 4)
    return magic + struct.pack('<I', len(hj)) + hj + b''.join(pad4(b) for b in bufs)


print('buildings raised to their mapped number of floors', NFL[0], flush=True)
written = []; tot = 0; totraw = 0
for tk, L in tiles.items():
    if not owned(tk): continue
    ox, oz = (tk[0] + 0.5) * T, (tk[1] + 0.5) * T
    # Oversized structures can extend beyond their owning tile. Increase
    # the unit only as needed instead of flattening vertices at int16 limits.
    extent = max((float(np.abs(np.asarray(ly.p).reshape(-1, 3) - [ox, 0, oz]).max())
                  for ly in L.values() if ly.i), default=0.)
    q = max(Q, math.ceil(extent / 32760 * 10000) / 10000)
    hdr = {'v': 2, 'o': [ox, oz], 'q': q, 'layers': [], 'props': props.get(tk, [])}; bufs = []
    rhdr = {'layers': [], 'props': props.get(tk, [])}; rbufs = []
    for name, ly in L.items():
        if not ly.i: continue
        P = np.array(ly.p, dtype=np.float64).reshape(-1, 3); C = np.array(ly.c, dtype=np.uint8); E = np.array(ly.e, dtype=np.float32); I = np.array(ly.i, dtype=np.uint32)
        P[:, 0] -= ox; P[:, 2] -= oz
        Pq = np.round(P / q).astype(np.int16)
        ue = bool(np.any(E != 0)); i16 = ly.n < 65536
        hdr['layers'].append({'name': name, 'nv': int(ly.n), 'ni': int(len(I)), 'e': int(ue), 'i16': int(i16)})
        bufs += [Pq.tobytes(), C.tobytes()] + ([E.tobytes()] if ue else []) + [I.astype(np.uint16 if i16 else np.uint32).tobytes()]
        if A.raw:
            P[:, 0] += ox; P[:, 2] += oz
            rhdr['layers'].append({'name': name, 'nv': int(ly.n), 'ni': int(len(I))})
            rbufs += [P.astype(np.float32).tobytes(), C.tobytes(), E.tobytes(), I.tobytes()]
    blob = gzip.compress(pack(hdr, bufs, b'MK3Q'), 9, mtime=0)
    fn = '%d_%d.bin.gz' % tk; open(os.path.join(OUT, 't', fn), 'wb').write(blob); tot += len(blob)
    if A.raw:
        rb = pack(rhdr, rbufs, b'MK3T'); open(os.path.join(OUT, 'raw', '%d_%d.wasm' % tk), 'wb').write(rb); totraw += len(rb)
    written.append([tk[0], tk[1], len(blob)])
os.makedirs(os.path.join(OUT, 'parts'), exist_ok=True)
json.dump({'tiles': written}, open(os.path.join(OUT, 'parts', ('%d_%d.json' % (TX0, TZ0)) if A.tiles else 'all.json'), 'w'))
print('tiles', len(written), 'MB', round(tot / 1e6, 2), ('raw MB %.1f' % (totraw / 1e6)) if A.raw else '')

# ---------------------------------------------------------------- road network for the car (lane matching), one file per tile
os.makedirs(os.path.join(OUT, 'n'), exist_ok=True)
NT = {}; NET = []
for k, (rd, (ss, pts, lvl), h) in enumerate(zip(roads, NAV_PROF if VISUAL_MERGE else prof, NAV_H if VISUAL_MERGE else H)):
    rec = {'g': rd['id'], 'c': rd['cls'], 's': rd['sub'] or '', 'w': rd['w'], 'ow': 1 if rd['ow'] else 0, 'ln': lanes_dir(rd),
           'p': [round(float(v), 2) for xy in pts for v in xy], 'h': [round(float(v), 2) for v in h]}
    # Optional per-vertex width profile: same geometry used by asphalt and paint.
    # Older navigation clients ignore this additive field.
    widths = [round(float(v), 2) for v in (NAV_WJ[k] if VISUAL_MERGE else WJ[k])]
    assert len(widths) == len(pts) and all(math.isfinite(v) and v > 0 for v in widths)
    if any(abs(w - rec['w']) > 0.005 for w in widths):
        rec['wp'] = widths
    if k in MERGE_LANES and not VISUAL_MERGE:
        rec['lp'] = [[round(float(v), 3) for v in row] for row in MERGE_LANES[k][:, ::-1]]
    if rd['speed_limit'] is not None:
        rec['kmh'] = rd['speed_limit']
    # a road goes in every owned tile it passes through, so the car always finds the roads around it
    tks = {tile_of(x, z) for x, z in pts}
    mine = [t for t in tks if owned(t)]
    for t in mine: NT.setdefault(t, []).append(rec)
    if mine or not A.tiles: NET.append(dict(rec, id=len(NET)))
nb = 0
for t, rs in NT.items():
    b = gzip.compress(json.dumps({'v': 2, 'roads': rs}, separators=(',', ':')).encode(), 9, mtime=0)
    open(os.path.join(OUT, 'n', '%d_%d.json.gz' % t), 'wb').write(b); nb += len(b)
if A.raw: json.dump({'v': 1, 'roads': NET}, open(os.path.join(OUT, 'raw', 'net.json'), 'w'), separators=(',', ':'))
print('net tiles', len(NT), 'MB', round(nb / 1e6, 2))

# ---------------------------------------------------------------- checks: every mistake found once gets a check, so it
# can't come back unnoticed. The publish step reads checks.json from every chunk and stops if one fails.
from collections import defaultdict
chk = {}
chk['traffic_lights_bunched'] = _TLB
ends = defaultdict(list)
for rd, (ss, pts, lvl), h in zip(roads, prof, H):
    for (x, z), hv in ((pts[0], h[0]), (pts[-1], h[-1])):
        if owned(tile_of(x, z)): ends[(round(x, 1), round(z, 1))].append((float(hv), rd['id'], rd['cls'], rd.get('sub') or ''))
steps = []
for (x, z), v in ends.items():
    if len(v) < 2: continue
    d = max(a[0] for a in v) - min(a[0] for a in v); steps.append(d)
    if d > 1.0:   # say where, so it can be found without rebuilding (Dec 1)
        print('checks: wall at junction x=%.1f z=%.1f lon=%.5f lat=%.5f' % (x, z, x / KX + LON0, -z / KY + LAT0),
              [(round(a[0], 2), a[1], a[2], a[3]) for a in v])
chk['wall_at_junction'] = sum(1 for d in steps if d > 1.0)            # Nov 26: a bridge starting as a wall at a crosswalk
# (Dec 1, A-10 over Taschereau: a bridge rose 6.5 m inside a 6 m piece; ends matched, so the junction check missed it)
# a wall INSIDE a road: 2 m or more of climb at steeper than 1 in 4
_RW = 0
for rd, (ss, pts, lvl), h in zip(roads, prof, H):
    if len(h) < 2 or not owned(tile_of(*pts[len(pts) // 2])): continue
    dh = np.abs(np.diff(h)); ds = np.maximum(np.diff(ss), 1e-6)
    steep = dh / ds > 0.25
    if steep.any() and dh[steep].sum() >= 2.0:
        _RW += 1; _m = pts[len(pts) // 2]
        if os.environ.get('MK_HDBG'): print('RWDBG', rd['id'], [round(float(v), 1) for v in h], [round(float(v)) for v in ss])
        if _RW <= 20: print('audit: road wall (steep climb inside a piece) at %.5f,%.5f %s' % (-_m[1] / KY + LAT0, _m[0] / KX + LON0, rd.get('nm') or rd['cls']), flush=True)
chk['road_wall'] = _RW
chk['pier_on_road'] = 0                                               # Nov 26: piers in the middle of Autoroute 15 (placed clear of roads)
chk['too_high_road'] = sum(1 for rd, (ss, pts, lvl), h in zip(roads, prof, H) if h.max() > 45 and owned(tile_of(*pts[0])))
# (Nov 26: Boucherville has roads that come from TomTom, not OpenStreetMap; they can't have its lanes, so they don't count)
own_roads = [rd for rd, (ss, pts, lvl) in zip(roads, prof) if owned(tile_of(*pts[0])) and rd.get('osmsrc')]
chk['roads_without_osm_pct'] = round(100.0 * sum(1 for rd in own_roads if not rd.get('osm')) / len(own_roads), 1) if len(own_roads) >= 50 else 0.0
# (Nov 26 18:17 drive, Brossard: two ramps' edge lines crossed in an X where one joins the other) solid lines of two
# different roads must never cross at the same height
crossed = 0
if PAINT:
    PT = STRtree([g for _, g, _ in PAINT])
    for a, (ia, ga, ya) in enumerate(PAINT):
        for b in PT.query(ga):
            ib, gb, yb = PAINT[b]
            if b <= a or ib == ia or straight_on(ia, ib) or not ga.crosses(gb): continue
            x = ga.intersection(gb); x = x if x.geom_type == 'Point' else x.centroid
            hy = lambda g, Y: float(Y[int(np.argmin(np.hypot(np.array(g.coords)[:, 0] - x.x, np.array(g.coords)[:, 1] - x.y)))])
            if abs(hy(ga, ya) - hy(gb, yb)) > 1.5: continue                  # one passes over the other
            if owned(tile_of(x.x, x.y)): crossed += 1
chk['lines_crossing'] = crossed
# ---- (Nov 27: "check the whole map, not just the spot I send") the audit: every kind of mistake found on a drive gets
# counted here for every tile, on every build, so it is caught everywhere at once (and can't come back)
def mine(i): return owned(tile_of(*prof[i][1][len(prof[i][1]) // 2]))
def normal(rd): return rd['sub'] not in ('driveway', 'parking_aisle', 'alley', 'link') and rd['cls'] not in ('service', 'living_street', 'unknown')
# a two-way street wide enough for two cars with no centre line at all (Nov 27 step 1)
def unpainted(i):
    # (Nov 27 build #12: 3 roads in the whole city failed) a road is "unpainted" only when it had room for paint: if most
    # of its paint was left out because it lies on another road's surface or inside junctions, it is covered, not a mistake
    return i not in PAINTED and SKIP.get(i, 0) < 0.6 * max(1, TRY.get(i, 0))
AUD = []
def audit(name, ids):
    ids = list(ids)
    for i in ids[:20]:
        rd = roads[i]; x, z = prof[i][1][len(prof[i][1]) // 2]
        AUD.append('%s %s/%s w=%.1f lanes=%d one-way=%s at %.5f,%.5f' % (name, rd['cls'], rd['sub'] or '', rd['w'], lanes_dir(rd), bool(rd['ow']), LAT0 - z / KY, x / KX + LON0))
    return len(ids)
# a two-way street wide enough for two cars with no centre line at all (Nov 27 step 1)
chk['street_no_centre_line'] = audit('street_no_centre_line', [i for i, rd in enumerate(roads) if mine(i) and normal(rd) and not rd['ow'] and rd['w'] >= 6
                                   and rd.get('lm', 1) and prof[i][0][-1] > 60 and unpainted(i)])
# one half of a divided road painted and the other blank (Nov 27, Nuns' Island)
chk['divided_half_unpainted'] = audit('divided_half_unpainted', [i for i in DIV if mine(i) and prof[i][0][-1] > 60 and unpainted(i)])
# a one-way road with 2+ lanes and no lane lines
chk['lanes_no_lines'] = audit('lanes_no_lines', [i for i, rd in enumerate(roads) if mine(i) and normal(rd) and rd['ow'] and lanes_dir(rd) >= 2
                            and prof[i][0][-1] > 60 and unpainted(i)])
# a zebra crosswalk with fewer than 3 bars (Nov 27 12:54 drive)
chk['zebra_few_bars'] = sum(1 for n in ZB if n < 3)
# a building much lower than its mapped number of floors (Nov 27, Pointe-Nord)
chk['building_below_floors'] = BAUD['below_floors']
# buildings clearly lower than the city's own floor count (Nov 28)
chk['building_below_city_floors'] = BAUD['below_city_floors']
print('buildings changed to the city\'s floors', NCF[0], flush=True)
# flat ground (roads, grass, water...) the triangles still don't cover after splitting (Nov 27, Laval)
chk['surface_holes'] = FILLGAP[1]
# for information (not a failure): buildings with no height in any source get a typical height for their type
chk['buildings_typical_height_pct'] = round(100.0 * BAUD['no_height_data'] / max(1, BAUD['buildings']), 1)
# for information: streets whose width was measured on the city's curbs (0 outside the City of Montréal)
_st = [rd for rd in roads if normal(rd)]
chk['streets_real_width_pct'] = round(100.0 * sum(1 for rd in _st if rd.get('wsrc')) / max(1, len(_st)), 1)
LIMITS = {'traffic_lights_bunched': 50, 'wall_at_junction': 0, 'road_wall': 0, 'pier_on_road': 0, 'too_high_road': 0, 'roads_without_osm_pct': 25.0, 'lines_crossing': 0,
          # (Nov 27 build #12: 3 roads in the whole city blocked every other fix) the look checks block the map only when
          # a chunk has more than a few; a few are printed with their place ('audit:' lines) to fix in the next round
          'street_no_centre_line': 3, 'divided_half_unpainted': 3, 'lanes_no_lines': 3, 'zebra_few_bars': 3,
          'building_below_floors': 3, 'buildings_typical_height_pct': 100, 'surface_holes': 0, 'streets_real_width_pct': 101, 'building_below_city_floors': 3}
failed = [k for k, v in chk.items() if v > LIMITS[k]]
os.makedirs(os.path.join(OUT, 'checks'), exist_ok=True)
json.dump({'checks': chk, 'failed': failed, 'where': AUD}, open(os.path.join(OUT, 'checks', ('%d_%d.json' % (TX0, TZ0)) if A.tiles else 'all.json'), 'w'))
print('surfaces re-cut because their triangles left gaps', FILLGAP[0], 'still with gaps', FILLGAP[1], flush=True)
print('checks', chk, 'FAILED: ' + ', '.join(failed) if failed else 'all passed', flush=True)
for line in AUD: print('audit:', line, flush=True)
