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
