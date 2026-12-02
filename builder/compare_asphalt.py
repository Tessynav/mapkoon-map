"""Compare final quantized ground-road meshes, not intermediate road widths."""
import gzip,json,struct,sys
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon,box
from shapely.ops import unary_union
from plan import LON0,LAT0,KX,KY,T

def ground(root,region):
    polys=[]
    for f in (root/'t').glob('*.bin.gz'):
        raw=gzip.decompress(f.read_bytes())
        assert raw[:4]==b'MK3Q'
        n=struct.unpack_from('<I',raw,4)[0]
        h=json.loads(raw[8:8+n]); off=8+n
        def read(dtype,count):
            nonlocal off
            a=np.frombuffer(raw,dtype=dtype,count=count,offset=off)
            off+=(a.nbytes+3)//4*4
            return a
        for layer in h['layers']:
            nv,ni=layer['nv'],layer['ni']
            p=read('<i2',nv*3).reshape(-1,3)*h['q']
            colors=read('u1',nv*3).reshape(-1,3)
            if layer['e']: read('<f4',nv)
            ids=read('<u2' if layer['i16'] else '<u4',ni)
            if layer['name']!='road': continue
            p[:,0]+=h['o'][0];p[:,2]+=h['o'][1]
            for ix in ids.reshape(-1,3):
                if not np.all(colors[ix]==[58,61,68]): continue
                tri=p[ix]
                if np.max(abs(tri[:,1]-.06))>.025: continue
                g=Polygon(tri[:,[0,2]])
                if g.is_valid and g.area>0 and g.intersects(region):
                    polys.append(g.intersection(region))
        assert off==len(raw)
    return unary_union(polys)

def svg_shape(g,fill):
    if g.is_empty:return ''
    if g.geom_type=='Polygon':
        rings=[g.exterior,*g.interiors]
        d=' '.join('M '+' L '.join(f'{x:.3f},{y:.3f}' for x,y in r.coords)+' Z' for r in rings)
        return f'<path d="{d}" fill="{fill}" fill-rule="evenodd"/>'
    return ''.join(svg_shape(p,fill) for p in getattr(g,'geoms',[]))

def main():
    a,b,out=map(Path,sys.argv[1:4]);out.mkdir(exist_ok=True)
    idx=json.loads((b/'index.json').read_text())
    owned={(x,z) for x,z,_ in idx['tiles']}
    rows=json.loads((b/'reference-changes.json').read_text()) if (b/'reference-changes.json').exists() else [dict(lat=45.4578,lon=-73.5431)]
    report=[]
    for r in rows:
        x=(r['lon']-LON0)*KX;z=(LAT0-r['lat'])*KY
        if (int(np.floor(x/T)),int(np.floor(z/T))) not in owned:continue
        if len(report)>=5:break
        region=box(x-60,z-60,x+60,z+60)
        if 'road' not in r:
            region=box((-73.5440-LON0)*KX,(LAT0-45.4584)*KY,(-73.5422-LON0)*KX,(LAT0-45.4572)*KY)
        xmin,zmin,xmax,zmax=region.bounds
        before,after=ground(a,region),ground(b,region)
        added=after.difference(before);removed=before.difference(after)
        common=before.intersection(after)
        row=dict(r,added_m2=added.area,removed_m2=removed.area,before_m2=before.area,after_m2=after.area)
        report.append(row)
        picture=svg_shape(common,'#50565d')+svg_shape(added,'#35d07f')+svg_shape(removed,'#ff5964')
        (out/f'location-{len(report)}.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{xmin} {zmin} {xmax-xmin} {zmax-zmin}" width="720" height="720"><rect x="{xmin}" y="{zmin}" width="{xmax-xmin}" height="{zmax-zmin}" fill="#d9ded6"/>{picture}</svg>')
        print('mesh comparison:',json.dumps(row),flush=True)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    assert report
if __name__=='__main__':main()
