#!/usr/bin/env python3
"""Compare standalone BA from an identical, deterministically perturbed model.

This is a shared-initialization diagnostic, not an independent SfM accuracy
benchmark. Both solvers retain their production convergence/gauge defaults.
"""
import argparse
import json
import os
from pathlib import Path
import statistics

from benchmark_scene_colmap import command,digest
from benchmark_sfm import model_stats,perturb_model
from navi_sfm_benchmark import save


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-model',type=Path,required=True)
    parser.add_argument('--colite',type=Path,required=True)
    parser.add_argument('--colmap',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--max-num-iterations',type=int,default=50)
    parser.add_argument('--stage-timeout',type=int,default=3600)
    parser.add_argument('--profile-solves',action='store_true')
    args=parser.parse_args()
    if min(args.repeats,args.max_num_iterations,args.stage_timeout)<1:
        parser.error('repeat count, iteration limit and timeout must be positive')
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    source=args.input_model.resolve()
    source_manifest={name:digest(source/name) for name in ['cameras.txt','images.txt','points3D.txt']}
    seed=output/'seed'
    perturb_model(source,seed)
    manifest={name:digest(seed/name) for name in source_manifest}
    executables=dict(colite=args.colite.resolve(),colmap=args.colmap.resolve())
    env=dict(os.environ,QT_QPA_PLATFORM='offscreen',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',LC_ALL='C')
    if args.profile_solves:
        env['GLOG_vmodule']='local_bundle_adjuster=1,global_bundle_adjuster=1'
    report=dict(source=str(source),source_sha256=source_manifest,seed_sha256=manifest,
        executable_sha256={key:digest(path) for key,path in executables.items()},
        shared_input_model=model_stats(seed),max_num_iterations=args.max_num_iterations,
        convergence_and_gauge='production defaults; not identical iteration trajectories',
        loss='production TRIVIAL defaults',position_priors_used=False,
        environment_overrides={k:env[k] for k in ['QT_QPA_PLATFORM','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','LC_ALL',*(['GLOG_vmodule'] if args.profile_solves else [])]},trials=[])
    for repeat in range(1,args.repeats+1):
        for engine in (['colite','colmap'] if repeat%2 else ['colmap','colite']):
            folder=output/f'repeat_{repeat}'/engine
            model=folder/'model'
            model.mkdir(parents=True)
            result=command(folder,'ba',[executables[engine],'bundle_adjuster',
                '--input_path',seed,'--output_path',model,
                '--BundleAdjustmentCeres.max_num_iterations',args.max_num_iterations,
                '--BundleAdjustment.refine_focal_length','1',
                '--BundleAdjustment.refine_principal_point','0','--BundleAdjustment.refine_extra_params','1'],env,args.stage_timeout)
            trial=dict(engine=engine,repeat=repeat,command=result)
            if result['returncode']==0:
                text=model
                if engine=='colmap':
                    text=folder/'txt'
                    text.mkdir()
                    conversion=command(folder,'convert',[executables['colmap'],'model_converter',
                        '--input_path',model,'--output_path',text,'--output_type','TXT'],env,args.stage_timeout)
                    if conversion['returncode']!=0:
                        raise RuntimeError('BA model conversion failed')
                trial['output_model']=str(text)
                trial['model']=model_stats(text)
                for key in ['images','points','observations','duplicate_views']:
                    if trial['model'][key]!=report['shared_input_model'][key]:
                        raise RuntimeError(f'BA changed input topology: {key}')
            trial['txt_conversion_wall_seconds']=json.loads((folder/'convert.json').read_text())['wall_seconds'] if (folder/'convert.json').is_file() else 0
            trial['with_txt_export_wall_seconds']=result['wall_seconds']+trial['txt_conversion_wall_seconds']
            report['trials'].append(trial)
            save(folder/'report.json',trial)
            save(output/'report.json',report)
    for name,expected in manifest.items():
        if digest(seed/name)!=expected or digest(source/name)!=source_manifest[name]:
            raise RuntimeError('BA input modified')
    for engine,path in executables.items():
        if digest(path)!=report['executable_sha256'][engine]:
            raise RuntimeError('Executable modified')
    report['summary']={engine:dict(
        successful_runs=sum(t['command']['returncode']==0 for t in report['trials'] if t['engine']==engine),
        seconds_median=statistics.median(t['command']['wall_seconds'] for t in report['trials'] if t['engine']==engine),
        with_txt_export_seconds_median=statistics.median(t['with_txt_export_wall_seconds'] for t in report['trials'] if t['engine']==engine),
        observation_rmse=[t['model']['observation_rmse'] for t in report['trials'] if t['engine']==engine and 'model' in t])
        for engine in executables}
    save(output/'report.json',report)
    print(json.dumps(report['summary'],indent=2),flush=True)


if __name__=='__main__':
    main()
