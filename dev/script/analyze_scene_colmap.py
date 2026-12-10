#!/usr/bin/env python3
"""Extract scene EXIF metadata and evaluate optional GPS fit diagnostics.

Embedded GPS has unknown provenance/accuracy. Fitted residuals are auxiliary
trajectory consistency metrics, not independent ground-truth pose errors.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics

import numpy as np

from navi_sfm_benchmark import read_poses, save
from _project_paths import add_release_scripts

add_release_scripts()
from analyze_sfm_geometric_merges import read_model


def fit_centers(source, target):
    source, target = np.asarray(source,dtype=float),np.asarray(target,dtype=float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=3:
        raise ValueError('Expected matching Nx3 arrays')
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError('Non-finite camera centers')
    if len(source)<3:
        return dict(valid=False)
    x,y = source-source.mean(axis=0),target-target.mean(axis=0)
    u,singular,vt = np.linalg.svd(x.T@y)
    if singular[0]<=0 or singular[1]<=singular[0]*1e-12:
        return dict(valid=False)
    correction = np.diag([1,1,np.linalg.det(vt.T@u.T)])
    rotation = vt.T@correction@u.T
    scale = float(np.sum(singular*np.diag(correction))/np.sum(x*x))
    translation = target.mean(axis=0)-scale*rotation@source.mean(axis=0)
    aligned = scale*source@rotation.T+translation
    error = aligned-target
    distances = np.linalg.norm(error,axis=1)
    return dict(valid=True,scale=scale,rotation=rotation.tolist(),translation=translation.tolist(),
        aligned_centers=aligned.tolist(),errors=distances.tolist(),
        rmse=float(np.sqrt(np.mean(distances**2))),median=float(np.median(distances)),
        p95=float(np.percentile(distances,95)),maximum=float(np.max(distances)),
        horizontal_rmse=float(np.sqrt(np.mean(np.sum(error[:,:2]**2,axis=1)))),
        vertical_rmse=float(np.sqrt(np.mean(error[:,2]**2))))


def geodetic_ecef(lat,lon,alt):
    lat,lon = np.radians([lat,lon])
    a,e2 = 6378137.0,6.6943799901413165e-3
    n = a/np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(n+alt)*np.cos(lat)*np.cos(lon),
                     (n+alt)*np.cos(lat)*np.sin(lon),(n*(1-e2)+alt)*np.sin(lat)])


def metadata(images):
    from PIL import Image
    records,gps = {},{}
    for path in sorted(images.iterdir()):
        if not path.is_file() or path.suffix.lower() not in ['.jpg','.jpeg','.png','.tif','.tiff']:
            continue
        with Image.open(path) as image:
            exif = image.getexif()
            detail = exif.get_ifd(34665)
            orientation=int(exif.get(274,1))
            width,height=(image.height,image.width) if orientation in [5,6,7,8] else image.size
            record = dict(width=width,height=height,raw_width=image.width,raw_height=image.height,orientation=orientation,
                          make=str(exif.get(271,'')),camera=str(exif.get(272,'')),
                          focal_mm=float(detail[37386]) if detail.get(37386) else None)
            g = exif.get_ifd(34853)
            if all(k in g for k in [1,2,3,4,6]):
                def degrees(v):
                    return float(v[0])+float(v[1])/60+float(v[2])/3600
                lat = degrees(g[2])*(-1 if g[1]=='S' else 1)
                lon = degrees(g[4])*(-1 if g[3]=='W' else 1)
                altitude_ref = g.get(5,0)
                below = altitude_ref==1 or altitude_ref==b'\x01'
                alt = float(g[6])*(-1 if below else 1)
                values = [lat,lon,alt]
                if np.isfinite(values).all() and abs(lat)<=90 and abs(lon)<=180:
                    gps[path.name] = values
                    record['gps_lat_lon_alt'] = values
                    record['gps_altitude_reference_explicit'] = 5 in g
            records[path.name] = record
    result = dict(image_path=str(images.resolve()),image_count=len(records),images=records,
        gps_role='evaluation only; embedded GPS provenance, accuracy and altitude datum unverified',
        gps_images=len(gps))
    if gps:
        origin = np.mean(list(gps.values()),axis=0)
        lat,lon = np.radians(origin[:2])
        r = np.array([[-np.sin(lon),np.cos(lon),0],
                      [-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)],
                      [np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]])
        ecef = geodetic_ecef(*origin)
        enu = {name:(r@(geodetic_ecef(*value)-ecef)).tolist() for name,value in gps.items()}
        for name,value in enu.items():
            records[name]['gps_enu_m'] = value
        result['gps_enu_origin_lat_lon_alt'] = origin.tolist()
        result['gps_extent_enu_m'] = np.ptp(list(enu.values()),axis=0).tolist()
        result['gps_unique_positions'] = len(set(map(tuple,gps.values())))
    return result


def evaluate_gps(poses, records):
    common = sorted(name for name in poses if 'gps_enu_m' in records.get(name,{}))
    result = fit_centers([poses[name][1] for name in common],
                         [records[name]['gps_enu_m'] for name in common]) if common else dict(valid=False)
    result.update(common_images=len(common),names=common,
                  role='Sim(3)-fitted embedded GPS residual, not ground-truth pose accuracy')
    return result


def observation_grid(model, records, columns=16, rows=12):
    """Measure image-space occupancy, not scene completeness or accuracy."""
    _,images,points=read_model(model)
    names={}
    with (model/'images.txt').open() as stream:
        for line in stream:
            if not line.strip() or line.startswith('#'):
                continue
            fields=line.split(maxsplit=9)
            names[int(fields[0])]=fields[9].strip()
            next(stream)
    observed={image:set() for image in images}
    for _,track in points.values():
        for image,index in track:
            observed[image].add(index)
    result={}
    for image,indices in observed.items():
        name=names[image]
        record=records[name]
        xy=images[image][3][sorted(indices)] if indices else np.empty((0,2))
        valid=(np.isfinite(xy).all(axis=1) & (xy[:,0]>=0) & (xy[:,0]<record['width'])
               & (xy[:,1]>=0) & (xy[:,1]<record['height']))
        bins=np.floor(xy[valid]/[record['width'],record['height']]*[columns,rows]).astype(int)
        cells=sorted(set((bins[:,1]*columns+bins[:,0]).tolist()))
        result[name]=dict(observed_features=len(indices),occupied_cells=cells,
                          occupied_fraction=len(cells)/(columns*rows))
    return dict(columns=columns,rows=rows,images=result,
                mean_occupied_fraction=float(np.mean([v['occupied_fraction'] for v in result.values()])) if result else None)


def parse_ba_solves(log):
    pattern=re.compile(r'^[IWEF](\d{4}) (\d{2}:\d{2}:\d{2}\.\d+).*?\b(Local|Global) BA (begin|end):?\s*(.*)$')
    active,solves={},[]
    unmatched=0
    for line in log.splitlines():
        match=pattern.match(line)
        if not match:
            continue
        day,clock,kind,event,details=match.groups()
        stamp=datetime.strptime('2000'+day+' '+clock,'%Y%m%d %H:%M:%S.%f')
        if event=='begin':
            unmatched+=int(kind in active)
            active[kind]=(stamp,details)
        elif kind in active:
            start,initial=active.pop(kind)
            elapsed=(stamp-start).total_seconds()
            if elapsed<0:
                raise ValueError('BA timestamps moved backwards')
            solves.append(dict(kind=kind.lower(),seconds=elapsed,begin=initial,end=details))
        else:
            unmatched+=1
    return dict(solves=solves,unmatched_boundaries=unmatched+len(active),
        summary={kind:dict(calls=sum(s['kind']==kind for s in solves),
                           seconds=sum(s['seconds'] for s in solves if s['kind']==kind))
                 for kind in ['local','global']},
        scope='Ceres Solve begin/end intervals; excludes problem construction, geometry updates and I/O')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    p = sub.add_parser('metadata')
    p.add_argument('--image-path',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p = sub.add_parser('profile')
    p.add_argument('--log',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('--benchmark-root',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command=='metadata':
        result = metadata(args.image_path)
    elif args.command=='profile':
        result=parse_ba_solves(args.log.read_text())
    else:
        report = json.loads((args.benchmark_root/'report.json').read_text())
        records = json.loads(args.metadata.read_text())['images']
        environment = json.loads((args.benchmark_root/'environment.json').read_text())
        if set(records)!=set(environment['input_images']):
            raise ValueError('Metadata image list differs from the benchmark')
        result = dict(reference_kind='embedded GPS, unknown provenance and accuracy; evaluation only',trials=[])
        for trial in report['trials']:
            if not trial['exported_models']:
                continue
            poses = read_poses(Path(trial['exported_models'][0]['path']))
            entry=dict(engine=trial['engine'],repeat=trial['repeat'],gps_fit=evaluate_gps(poses,records))
            if trial['repeat']==1:
                entry['observation_grid']=observation_grid(Path(trial['exported_models'][0]['path']),records)
            result['trials'].append(entry)
        result['summary']={}
        for engine in ['colite','colmap']:
            trials=[t for t in result['trials'] if t['engine']==engine and t['gps_fit']['valid']]
            result['summary'][engine]={key:statistics.median(t['gps_fit'][key] for t in trials)
                for key in ['rmse','median','p95','maximum','horizontal_rmse','vertical_rmse']} if trials else {}
    save(args.output,result)


if __name__=='__main__':
    main()
