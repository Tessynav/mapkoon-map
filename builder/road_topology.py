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

if __name__=="__main__":
    counts,groups=inventory(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(counts,indent=2))
    Path(sys.argv[2]).write_text(json.dumps({"counts":counts,"connectors":groups}))
