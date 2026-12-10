#!/usr/bin/env python3
"""Fresh serial Colite/COLMAP scene benchmark, without pose ground truth.

Uses the same explicit settings as the NAVI benchmark, logs GNU time resources,
and evaluates every exported fragment separately. GPS priors are disabled.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time

from benchmark_navi_colmap import sfm_arguments
from benchmark_sfm import database_stats, model_stats, workspace_stats
from navi_sfm_benchmark import evaluate, read_poses, save


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def command(folder, name, argv, env, timeout, resume=False):
    argv = list(map(str,argv))
    record = folder/f'{name}.json'
    if resume and record.is_file():
        previous = json.loads(record.read_text())
        if previous['returncode']==0:
            if previous['argv']!=argv:
                raise ValueError(f'Successful stage arguments differ: {record}')
            return previous
        attempt = 1
        while (folder/f'{name}.attempt_{attempt}.json').exists():
            attempt += 1
        for path in list(folder.glob(f'{name}.*')):
            if '.attempt_' not in path.name:
                path.rename(folder/f'{name}.attempt_{attempt}{path.name[len(name):]}')
    resource = folder/f'{name}.resources.txt'
    started, timed_out = time.perf_counter(), False
    with (folder/f'{name}.stdout.log').open('w') as stdout, (folder/f'{name}.stderr.log').open('w') as stderr:
        process = subprocess.Popen(['/usr/bin/time','-v','-o',str(resource),*argv],
                                   env=env,stdout=stdout,stderr=stderr,start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid,signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL)
                process.wait()
            code = None
    resources = {}
    if resource.is_file():
        for line in resource.read_text().splitlines():
            if ': ' in line:
                key,value = line.strip().split(': ',1)
                resources[key] = value
    result = dict(argv=argv,returncode=code,timed_out=timed_out,
                  wall_seconds=time.perf_counter()-started,resources=resources)
    save(folder/f'{name}.json',result)
    print(folder.parent.name,folder.name,name,code,round(result['wall_seconds'],3),flush=True)
    return result


def collect_models(engine, folder, executable, env, timeout, names, resume=False):
    if engine=='colmap':
        models = []
        for path in sorted((folder/'sparse').glob('*')):
            if not (path/'images.bin').is_file():
                continue
            text = folder/'txt'/path.name
            text.mkdir(parents=True,exist_ok=resume)
            result = command(folder,f'convert_{path.name}',[executable,'model_converter',
                '--input_path',path,'--output_path',text,'--output_type','TXT'],env,timeout,resume=resume)
            if result['returncode'] != 0:
                raise RuntimeError(f'Conversion failed: {path}')
            models.append(text)
    else:
        sparse = folder/'workspace/sparse'
        models = sorted(p for p in (sparse/'models').glob('*') if (p/'images.txt').is_file())
        if not models and (sparse/'images.txt').is_file():
            models = [sparse]
    records,union = [],set()
    for path in models:
        poses = read_poses(path)
        unknown = poses.keys()-names
        if unknown:
            raise ValueError(f'Unexpected images: {unknown}')
        union.update(poses)
        records.append(dict(path=str(path),registered_images=len(poses),
                            missing_images=sorted(names-poses.keys()),model=model_stats(path)))
    records.sort(key=lambda row:(-row['registered_images'],row['path']))
    return records,len(union)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--colite',type=Path,required=True)
    parser.add_argument('--colmap',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--max-image-size',type=int,default=3200)
    parser.add_argument('--stage-timeout',type=int,default=3600)
    parser.add_argument('--resume',action='store_true',help='Reuse successful identical stages and retry recorded failures, preserving their logs')
    args = parser.parse_args()
    if min(args.repeats,args.max_image_size,args.stage_timeout)<1:
        parser.error('repeats, max-image-size and stage-timeout must be positive')
    images,output = args.image_path.resolve(),args.output.resolve()
    files = sorted(p for p in images.iterdir() if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.tif','.tiff'])
    if len(files)<3:
        parser.error('At least 3 images are required')
    output.mkdir(parents=True,exist_ok=args.resume)
    executables = dict(colite=args.colite.resolve(),colmap=args.colmap.resolve())
    env = dict(os.environ,QT_QPA_PLATFORM='offscreen',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',LC_ALL='C')
    manifest = {p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in files}
    environment = dict(executables={key:dict(path=str(path),sha256=digest(path)) for key,path in executables.items()},
        overrides={k:env[k] for k in ['QT_QPA_PLATFORM','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','LC_ALL']},
        cpu=subprocess.getoutput('lscpu'),gpu=subprocess.getoutput('nvidia-smi'),
        input_path=str(images),input_images=manifest)
    if args.resume:
        previous = json.loads((output/'environment.json').read_text())
        for key in ['executables','input_images','input_path','overrides']:
            if previous[key]!=environment[key]:
                raise ValueError(f'Resume environment differs: {key}')
    else:
        save(output/'environment.json',environment)
    report = dict(image_count=len(files),image_pairs=len(files)*(len(files)-1)//2,repeats=args.repeats,
        max_image_size=args.max_image_size,reference_kind='COLMAP reconstruction consistency; not ground truth',
        position_priors_used=False,timing_scope='serial fresh pipelines, startup and I/O included; evaluation and conversion excluded',
        stage_timeout_seconds=args.stage_timeout,trials=[],summary={})
    names = set(manifest)
    for repeat in range(1,args.repeats+1):
        current = {}
        for engine in (['colite','colmap'] if repeat%2 else ['colmap','colite']):
            folder = output/f'repeat_{repeat}'/engine
            folder.mkdir(parents=True,exist_ok=args.resume)
            feature,matching,mapping = sfm_arguments(images,args.max_image_size)
            if engine=='colmap':
                storage = ['--database_path',folder/'database.db']
                matching += ['--TwoViewGeometry.compute_relative_pose','1','--TwoViewGeometry.random_seed','0']
                (folder/'sparse').mkdir(exist_ok=args.resume)
                # Regular COLMAP mapper does not enable position priors. Its
                # internal use_prior_position option is not exposed by this CLI.
                mapping += ['--image_path',images,'--output_path',folder/'sparse']
            else:
                storage = ['--Colite.workspace_path',folder/'workspace']
                matching += ['--Colite.guided_match_ratio','0.8']
                mapping += ['--Colite.use_position_priors','0']
            trial = dict(engine=engine,repeat=repeat,stages={})
            for stage,module,options in [('extract','feature_extractor',feature),('match','exhaustive_matcher',matching),('mapper','mapper',mapping)]:
                if args.resume and not (folder/f'{stage}.json').exists() and (folder/f'{stage}.stdout.log').exists():
                    raise ValueError(f'Interrupted stage has partial outputs; archive its engine folder first: {folder}')
                result = command(folder,stage,[executables[engine],module,*storage,*options],env,args.stage_timeout,resume=args.resume)
                trial['stages'][stage] = result
                save(folder/'report.json',trial)
                if result['returncode'] != 0:
                    break
            trial['pipeline_returncode'] = result['returncode']
            trial['pipeline_wall_seconds'] = sum(v['wall_seconds'] for v in trial['stages'].values())
            if trial['stages'].get('match',{}).get('returncode')==0:
                trial['frontend'] = database_stats(folder/'database.db') if engine=='colmap' else workspace_stats(folder/'workspace')
            trial['exported_models'],trial['exported_registered_image_union'] = collect_models(engine,folder,executables['colmap'],env,args.stage_timeout,names,resume=args.resume)
            trial['txt_conversion_wall_seconds'] = sum(json.loads(path.read_text())['wall_seconds']
                                                       for path in folder.glob('convert_*.json'))
            trial['pipeline_with_txt_export_wall_seconds'] = trial['pipeline_wall_seconds']+trial['txt_conversion_wall_seconds']
            trial['registered_images'] = trial['exported_models'][0]['registered_images'] if trial['exported_models'] else 0
            if trial['exported_models']:
                trial['model'] = trial['exported_models'][0]['model']
            save(folder/'report.json',trial)
            report['trials'].append(trial)
            current[engine] = trial
            save(output/'report.json',report)
        if all(current[e]['exported_models'] for e in current):
            ref = read_poses(Path(current['colmap']['exported_models'][0]['path']))
            candidate = read_poses(Path(current['colite']['exported_models'][0]['path']))
            reference = dict(images={n:dict(rotation=r.tolist(),center=c.tolist()) for n,(r,c) in ref.items()})
            comparison = evaluate(reference,candidate)
            comparison['reference_kind'] = report['reference_kind']
            save(output/f'repeat_{repeat}'/'pose_consistency.json',comparison)
    for engine in executables:
        trials = [t for t in report['trials'] if t['engine']==engine]
        successful = [t for t in trials if t['pipeline_returncode']==0]
        report['summary'][engine] = dict(successful_pipeline_runs=len(successful),
            full_registration_runs=sum(t['registered_images']==len(files) for t in successful),
            registered_images=[t['registered_images'] for t in trials],
            pipeline_seconds_median=statistics.median(t['pipeline_wall_seconds'] for t in successful) if successful else None,
            pipeline_with_txt_export_seconds_median=statistics.median(t['pipeline_with_txt_export_wall_seconds'] for t in successful) if successful else None,
            stage_seconds_median={stage:statistics.median(t['stages'][stage]['wall_seconds'] for t in successful if stage in t['stages'])
                                  for stage in ['extract','match','mapper']} if successful else {})
    for name,record in manifest.items():
        if digest(images/name)!=record['sha256']:
            raise RuntimeError(f'Input modified: {name}')
    if any(digest(path)!=environment['executables'][key]['sha256'] for key,path in executables.items()):
        raise RuntimeError('Executable modified during benchmark')
    save(output/'report.json',report)
    print(json.dumps(report['summary'],indent=2),flush=True)


if __name__=='__main__':
    main()
