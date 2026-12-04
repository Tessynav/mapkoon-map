"""Experimental local-metre geometry primitive. Not wired into production.
Round interior corners only; retain endpoints and bound displacement.
Caller must verify topology, junction anchors, road clearance and reference data.
"""
import math

def round_corners(points, radius=12.0, max_deviation=0.75, step=1.0):
    if radius <= 0 or max_deviation <= 0 or step <= 0:
        raise ValueError("positive geometry parameters required")
    p = [tuple(map(float, q)) for q in points]
    if any(len(q)!=2 or not all(math.isfinite(v) for v in q) for q in p):
        raise ValueError("invalid coordinates")
    if len(p)<3: return p
    out=[p[0]]
    for a,b,c in zip(p,p[1:],p[2:]):
        u=(a[0]-b[0],a[1]-b[1]); v=(c[0]-b[0],c[1]-b[1])
        lu,lv=math.hypot(*u),math.hypot(*v)
        if min(lu,lv)<1e-6:
            out.append(b); continue
        u=tuple(x/lu for x in u); v=tuple(x/lv for x in v)
        angle=math.acos(max(-1.,min(1.,sum(x*y for x,y in zip(u,v)))))
        if angle<math.radians(30) or angle>math.radians(175):
            out.append(b); continue
        # Conservative bound: each point lies within trim of original vertex.
        trim=min(radius/math.tan(angle/2),lu*.4,lv*.4,max_deviation*2)
        start=tuple(x+trim*y for x,y in zip(b,u))
        end=tuple(x+trim*y for x,y in zip(b,v))
        n=max(4,math.ceil(2*trim/step))
        for i in range(n+1):
            t=i/n
            out.append(tuple((1-t)**2*x+2*t*(1-t)*y+t*t*z for x,y,z in zip(start,b,end)))
    out.append(p[-1])
    return out


def sample_stations(line, regular, controls):
    """Keep the source bends and fractional controls in the sampled line."""
    import numpy as np

    xy = np.asarray(line.coords)[:, :2]
    vertices = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    anchors = np.sort(np.r_[np.clip(vertices, 0, line.length),
                            np.asarray(controls) * line.length])
    anchors = anchors[np.r_[True, np.diff(anchors) > 1e-6]]
    nearest = np.searchsorted(anchors, regular)
    left = anchors[np.maximum(nearest - 1, 0)]
    right = anchors[np.minimum(nearest, len(anchors) - 1)]
    regular = regular[np.minimum(abs(regular - left), abs(regular - right)) >= 0.25]
    stations = np.sort(np.r_[anchors, regular])
    stations[-1] = line.length
    return stations


def merge_profile(distance, wide, narrow, side):
    """Open the extra road width toward the ramp, then return to the source line.

    Distances start at the common junction. Both width and offset settle
    before the opposite half of the road, where another junction may start.
    """
    import numpy as np

    reach = min(200., float(np.max(distance)) / 2)
    opening = min(100., reach * .7)

    def smooth(value):
        t = np.clip(value, 0., 1.)
        return t * t * (3 - 2 * t)

    gain = (wide - narrow) * smooth(distance / opening)
    direction = 1 if side == 'right' else -1  # local coordinates are east/south
    shift = direction * gain / 2 * (1 - smooth((distance - opening) / (reach - opening)))
    return narrow + gain, shift


def approach_profile(stations, points, height, widths, outward, reach, grade):
    """Match the junction tangent while retaining a bounded source approach."""
    import numpy as np

    tangent = (points[1] - points[0]) / (stations[1] - stations[0])
    correction = outward * np.dot(outward, tangent) - tangent
    # s(1-s/reach)^3 peaks at 27/256 of reach. Limit lateral
    # displacement while keeping the matched tangent at the junction.
    strength = np.linalg.norm(correction)
    if strength < 0.03:
        return stations, points, height, widths
    reach = min(reach, 0.85 * 256 / (27 * strength))
    if reach < 4:
        return stations, points, height, widths
    samples = np.unique(np.r_[stations, np.linspace(0, reach, math.ceil(reach * 2) + 1)])
    xy = np.column_stack([np.interp(samples, stations, axis) for axis in points.T])
    shift = samples * np.maximum(0., 1 - samples / reach)**3
    xy += shift[:, None] * correction
    height_samples = np.interp(samples, stations, height)
    actual = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    compare = min(4., reach / 3)
    ramp_grade = (np.interp(compare, actual, height_samples) - height[0]) / compare
    influence = (1 - compare / reach)**3
    correction = shift * (grade - ramp_grade) / influence
    vertical = .12 * np.tanh(correction / .12)
    return samples, xy, height_samples + vertical, np.interp(samples, stations, widths)


def lane_sections(width, full_width, seam_width, lanes, through, side):
    """Return lane widths from the unchanged edge toward the ramp."""
    import numpy as np

    progress = np.clip((width - seam_width) / (full_width - seam_width), 0., 1.)
    ordinary = full_width / lanes
    base = seam_width / through
    persisted = base + (ordinary - base) * progress
    slots = np.column_stack([persisted] * through + [ordinary * progress] * (lanes - through))
    return slots if side == 'right' else slots[:, ::-1]


def tile_runs(points, tile_size, max_segments=60):
    """Group ribbon segments by their midpoint tile, sharing seam vertices."""
    start = 0
    owner = None
    for k, (a, b) in enumerate(zip(points[:-1], points[1:])):
        tile = tuple(math.floor((x + y) / (2 * tile_size)) for x, y in zip(a, b))
        if owner is not None and (tile != owner or k - start == max_segments):
            yield start, k + 1, owner
            start = k
        owner = tile
    if owner is not None:
        yield start, len(points), owner


def fixed_speed_limit(rules):
    """Return a single explicit km/h limit only when it covers the whole road."""
    limits = set()
    whole_road = False
    for rule in rules:
        if rule.get('when') or rule.get('is_max_speed_variable'):
            return None
        speed = rule.get('max_speed')
        if not speed:
            continue
        value = speed.get('value')
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            return None
        unit = speed.get('unit')
        if unit not in ('km/h', 'mph'):
            return None
        limits.add(round(value * 1.609344 if unit == 'mph' else value))
        whole_road |= (rule.get('between') or [0., 1.]) == [0., 1.]
    return next(iter(limits)) if whole_road and len(limits) == 1 else None
