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
