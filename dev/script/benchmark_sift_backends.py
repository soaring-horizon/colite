#!/usr/bin/env python3
"""Compare native SIFT backends on identical images with fresh Linux workspaces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import time


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--colite', type=Path, required=True)
    parser.add_argument('--image-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-root', type=Path, required=True)
    parser.add_argument('--resource-probe', type=Path,
                        help='Benchmark wrapper reporting CUDA async pool used/reserved high-water marks')
    parser.add_argument('--backends', nargs='+', default=['cuda_vlfeat', 'cuda_opencv', 'vlsift', 'cvsift'],
                        choices=['cuda_vlfeat', 'cuda_opencv', 'vlsift', 'cvsift'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1 or len(set(args.backends)) != len(args.backends):
        parser.error('Expected positive repeats/threads and unique backends')
    args.output = args.output.resolve()
    args.native_root = args.native_root.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    args.native_root.mkdir(parents=True, exist_ok=False)
    executable = args.output/'colite'
    shutil.copy2(args.colite.resolve(), executable)
    probe = None
    if args.resource_probe:
        probe = args.output/'resource_probe'
        shutil.copy2(args.resource_probe.resolve(), probe)
    images = args.native_root/'images'
    images.mkdir()
    inputs = {p.name: digest(p) for p in sorted(args.image_path.resolve().iterdir())
              if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff')}
    if not inputs:
        raise ValueError('No input images')
    for name, expected in inputs.items():
        shutil.copy2(args.image_path/name, images/name)
        if digest(images/name) != expected:
            raise ValueError('Image copy differs: '+name)
    report = dict(binary_sha256=digest(executable), probe_sha256=digest(probe) if probe else None,
                  image_sha256=inputs, runs=[], summary={},
                  scope='Native feature_extractor process including decode, extraction and workspace write; '
                        'fresh output, Linux filesystem input/output, no cold-cache claim. '
                        'Peak RSS is host process memory and excludes GPU VRAM. '
                        'Backend native scale/orientation and budget semantics retained.',
                  environment={k: os.environ.get(k) for k in
                               ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LC_ALL')})
    for repeat in range(1, args.repeats+1):
        # Alternate order to reduce systematic ordering/cache effects.
        order = args.backends if repeat % 2 else list(reversed(args.backends))
        for backend in order:
            name = f'{backend}_repeat_{repeat}'
            workspace = args.native_root/name
            folder = args.output/name
            folder.mkdir()
            argv = [str(executable), 'feature_extractor', '--image_path', str(images),
                    '--Colite.workspace_path', str(workspace), '--ImageReader.single_camera', '1',
                    '--ImageReader.camera_model', 'SIMPLE_RADIAL', '--FeatureExtraction.use_gpu',
                    str(int(backend.startswith('cuda_'))), '--FeatureExtraction.gpu_index', '0',
                    '--FeatureExtraction.num_threads', str(args.threads),
                    '--FeatureExtraction.max_image_size', '3200', '--SiftExtraction.max_num_features', '8192',
                    '--Colite.feature_extractor', backend]
            if probe:
                argv[0] = str(probe)
                argv += ['--probe_stats_path', str(folder/'cuda_pool.json')]
            print('RUN '+name, flush=True)
            started = time.perf_counter()
            with (folder/'stdout.log').open('w') as stdout, (folder/'stderr.log').open('w') as stderr:
                process = subprocess.run(['/usr/bin/time', '-v', '-o', str(folder/'resources.txt'), *argv],
                                         stdout=stdout, stderr=stderr, timeout=7200)
            elapsed = time.perf_counter()-started
            resources = dict(line.strip().rsplit(': ', 1) for line in
                             (folder/'resources.txt').read_text().splitlines() if ': ' in line)
            row = dict(backend=backend, repeat=repeat, argv=argv, returncode=process.returncode,
                       wall_seconds=elapsed, peak_rss_mib=int(resources['Maximum resident set size (kbytes)'])/1024,
                       resources=resources)
            report['runs'].append(row)
            if process.returncode:
                (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
                raise RuntimeError('Extraction failed: '+name)
            if probe:
                row['cuda_allocation_pool'] = json.loads((folder/'cuda_pool.json').read_text())
            counts, files = {}, {}
            for feature in sorted((workspace/'features').glob('*.bin')):
                with feature.open('rb') as stream:
                    header = struct.unpack('<6I5Q', stream.read(64))
                if header[0] != 0x434C4654 or header[1] not in (2, 3) or header[6] != header[7] or header[8] != 128:
                    raise ValueError('Invalid SIFT feature shape')
                counts[feature.stem] = header[6]
                files[feature.name] = digest(feature)
            if len(counts) != len(inputs):
                raise ValueError('Image/feature file count differs')
            row.update(feature_counts=counts, total_features=sum(counts.values()),
                       feature_sha256=files, max_features=max(counts.values()),
                       summary=(workspace/'features/summary.txt').read_text())
            shutil.copy2(workspace/'features/summary.txt', folder/'summary.txt')
            if repeat == 1:
                shutil.copytree(workspace, folder/'workspace')
                # Keep the archived workspace usable after temporary input
                # images are removed. This happens after native timing.
                index = folder/'workspace/images.tsv'
                lines = []
                for line in index.read_text().splitlines():
                    if line and not line.startswith('#'):
                        fields = line.split('\t')
                        fields[3] = str(args.image_path.resolve()/fields[2])
                        line = '\t'.join(fields)
                    lines.append(line)
                index.write_text('\n'.join(lines)+'\n')
                row['archived_image_paths_remapped'] = True
            # This exact fresh workspace was created only by this iteration.
            if workspace.parent != args.native_root:
                raise ValueError('Unexpected workspace root')
            shutil.rmtree(workspace)
            (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
            print(f'DONE {name}: {elapsed:.3f}s / {row["peak_rss_mib"]:.2f} MiB / '
                  f'{row["total_features"]} features', flush=True)
    for backend in args.backends:
        runs = [r for r in report['runs'] if r['backend'] == backend]
        report['summary'][backend] = dict(seconds_median=statistics.median(r['wall_seconds'] for r in runs),
            peak_rss_mib_median=statistics.median(r['peak_rss_mib'] for r in runs),
            feature_totals=[r['total_features'] for r in runs],
            features_bitwise_repeatable=all(r['feature_sha256']==runs[0]['feature_sha256'] for r in runs))
        if probe and runs[0]['cuda_allocation_pool']['cuda_async_pool_used_high_bytes'] is not None:
            report['summary'][backend]['cuda_pool_used_peak_mib_median'] = statistics.median(
                r['cuda_allocation_pool']['cuda_async_pool_used_high_bytes']/1048576 for r in runs)
            report['summary'][backend]['cuda_pool_reserved_peak_mib_median'] = statistics.median(
                r['cuda_allocation_pool']['cuda_async_pool_reserved_high_bytes']/1048576 for r in runs)
    report['images_unchanged'] = all(digest(images/name)==expected for name,expected in inputs.items())
    if not report['images_unchanged'] or digest(executable) != report['binary_sha256']:
        raise ValueError('Frozen inputs or binary changed')
    if probe and digest(probe) != report['probe_sha256']:
        raise ValueError('Resource probe changed')
    (args.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    shutil.rmtree(images)
    args.native_root.rmdir()


if __name__ == '__main__':
    main()
