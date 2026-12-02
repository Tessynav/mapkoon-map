"""Experimental lane geometry, independent of road reference centerline.
Offsets are metres, positive to the left in direction of travel.
Side must be supplied by verified topology or reference evidence.
"""
import math

def transition(before, after, side, length, distance, lane_width=3.5):
    """Return persistent lane slots and their lateral boundaries.
    Slot zero is anchored at the unchanged edge. Added/dropped slots
    taper at the specified side. No lane identity is inferred here.
    """
    if not all(isinstance(n, int) and n > 0 for n in (before, after)):
        raise ValueError("positive integer lane counts required")
    if side not in ("left", "right"):
        raise ValueError("transition side must be known")
    if not all(math.isfinite(x) for x in (length, distance, lane_width)) or length <= 0 or lane_width <= 0:
        raise ValueError("invalid dimensions")
    t = min(1., max(0., distance / length))
    u = t*t*(3-2*t)
    sign = 1 if side == "left" else -1
    anchor = -sign * min(before, after)*lane_width/2
    result = []
    edge = anchor
    for i in range(max(before, after)):
        w = lane_width * ((1-u)*(i < before) + u*(i < after))
        end = edge + sign*w
        result.append(dict(slot=i, center=(edge+end)/2, width=w,
                           bounds=sorted((edge,end)), through=i<min(before,after)))
        edge = end
    return result

def candidate_side(travel, branches, min_angle=5., max_angle=60.):
    """Conservative side hypothesis from outward ramp vectors.
    Coordinates are east/north, travel points forward. Branch vectors
    must point away from the junction. Caller supplies only relevant ramps.
    This is evidence, not verified lane geometry.
    """
    if not 0 < min_angle < max_angle < 90:
        raise ValueError("invalid angle thresholds")
    def unit(v):
        if len(v)!=2 or not all(math.isfinite(x) for x in v):
            return None
        n=math.hypot(*v)
        return (v[0]/n,v[1]/n) if n>1e-9 else None
    t=unit(travel)
    if t is None or not branches:
        return None
    sides=set()
    for branch in branches:
        b=unit(branch)
        if b is None:
            return None
        dot=t[0]*b[0]+t[1]*b[1]
        cross=t[0]*b[1]-t[1]*b[0]
        angle=math.degrees(math.atan2(abs(cross),abs(dot)))
        if not min_angle <= angle <= max_angle:
            return None
        sides.add("left" if cross>0 else "right")
    return next(iter(sides)) if len(sides)==1 else None


def anchored_transition(before_widths, after_widths, side, length, distance, edge_start, edge_end):
    """Interpolate cross sections relative to supplied reference edges.
    Width arrays are ordered from the unchanged edge. Missing slots taper
    to zero. Edges must be derived from external geometry, not guessed here.
    """
    a,b=list(before_widths),list(after_widths)
    if not a or not b or side not in ('left','right'):
        raise ValueError('invalid lane configuration')
    if not all(math.isfinite(v) and v>0 for v in a+b):
        raise ValueError('invalid lane widths')
    if not all(math.isfinite(v) for v in (length,distance,edge_start,edge_end)) or length<=0:
        raise ValueError('invalid reference dimensions')
    t=max(0.,min(1.,distance/length))
    u=t*t*(3-2*t)
    edge=edge_start+(edge_end-edge_start)*u
    sign=1 if side=='left' else -1
    result=[]
    for i in range(max(len(a),len(b))):
        w=(a[i] if i<len(a) else 0.)*(1-u)+(b[i] if i<len(b) else 0.)*u
        end=edge+sign*w
        result.append(dict(slot=i,width=w,center=(edge+end)/2,
                           bounds=sorted((edge,end)),through=i<min(len(a),len(b))))
        edge=end
    return result


def seam_lane_centers(count_a, count_b, seam_width, side):
    """Experimental common cross section, rightmost-zero indexing.
    At the seam only through slots occupy width; added/dropped slots
    collapse at the changing edge. Does not move the source centerline.
    Returns offsets positive left, and lane widths, for each road.
    """
    if not all(isinstance(n,int) and n>0 for n in (count_a,count_b)):
        raise ValueError('invalid lane counts')
    if side not in ('left','right') or not math.isfinite(seam_width) or seam_width<=0:
        raise ValueError('invalid seam geometry')
    n=min(count_a,count_b)
    def section(count):
        extra=count-n
        widths=([0.]*extra+[seam_width/n]*n if side=='right'
                else [seam_width/n]*n+[0.]*extra)
        edge=-seam_width/2
        result=[]
        for w in widths:
            result.append((edge+w/2,w))
            edge+=w
        return result
    return section(count_a),section(count_b)
