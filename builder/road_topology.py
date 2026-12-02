"""Read-only source topology inventory. No inferred lane connections."""
import json
import sys
from collections import defaultdict, Counter
from pathlib import Path
import math

def inventory(records):
    groups=defaultdict(set)
    counts=Counter()
    for r in records:
        if r.get("subtype")!="road":
            continue
        counts["roads"]+=1
        connectors=r.get("connectors") or []
        if isinstance(connectors,str):
            connectors=json.loads(connectors)
        valid=0
        for c in connectors:
            if not isinstance(c,dict):
                counts["invalid_connectors"]+=1
                continue
            key=c.get("connector_id")
            at=c.get("at")
            if not isinstance(key,str) or not key or not isinstance(at,(int,float)) or not math.isfinite(at) or not 0<=at<=1:
                counts["invalid_connectors"]+=1
                continue
            groups[key].add((r["id"],float(at)))
            valid+=1
            counts["endpoint_occurrences" if at in (0,1) else "interior_occurrences"]+=1
        counts["roads_with_connectors" if valid else "roads_without_connectors"]+=1
    counts["unique_connectors"]=len(groups)
    counts["shared_connectors"]=sum(len({r for r,a in v})>1 for v in groups.values())
    counts["single_road_connectors"]=len(groups)-counts["shared_connectors"]
    return dict(counts), {k:sorted(v) for k,v in groups.items()}

def part_connectors(source_id, connectors, start, end, eps=1e-9):
    """Preserve source connector IDs and synthetic split identities.
    Ranges must use the same linear reference system as connectors.
    Synthetic IDs are scoped to the original road, never coordinates.
    """
    if not 0 <= start < end <= 1:
        raise ValueError("invalid split range")
    result=[]
    for c in connectors or []:
        at=c["at"]
        if start-eps <= at <= end+eps:
            result.append((("source",c["connector_id"]),max(0.,min(1.,(at-start)/(end-start)))))
    for at,local in ((start,0.),(end,1.)):
        if not any(abs(pos-local)<=eps for _,pos in result):
            result.append((("split",source_id,round(at,12)),local))
    return sorted(result,key=lambda x:x[1])

def endpoint_index(parts):
    """Index physical endpoints only; interior connections stay explicit."""
    index=defaultdict(set)
    for part_id, connectors in parts:
        for key,at in connectors:
            if at in (0.,1.):
                index[key].add((part_id,int(at)))
    return index

def projected_fraction(fraction, geographic, projected):
    """Convert ellipsoidal length fraction to projected polyline fraction.
    Interpolation within each source edge is linear in its projected endpoints.
    """
    from pyproj import Geod
    from bisect import bisect_right
    from itertools import accumulate
    if not 0 <= fraction <= 1 or len(geographic)!=len(projected) or len(geographic)<2:
        raise ValueError("invalid linear reference")
    if fraction in (0,1):
        return float(fraction)
    geod=Geod(ellps="WGS84")
    geo=[geod.inv(*a[:2],*b[:2])[2] for a,b in zip(geographic,geographic[1:])]
    planar=[math.dist(a[:2],b[:2]) for a,b in zip(projected,projected[1:])]
    g=[0.,*accumulate(geo)]
    p=[0.,*accumulate(planar)]
    if not g[-1] or not p[-1]:
        raise ValueError("zero length road")
    target=fraction*g[-1]
    i=min(len(geo)-1,bisect_right(g,target)-1)
    u=(target-g[i])/geo[i] if geo[i] else 0.
    return (p[i]+u*planar[i])/p[-1]

if __name__=="__main__":
    counts,groups=inventory(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(counts,indent=2))
    Path(sys.argv[2]).write_text(json.dumps({"counts":counts,"connectors":groups}))
