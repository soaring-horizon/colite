#!/usr/bin/env python3
"""Complete selected local NAVI scenes from the pinned official v1.5 archive.

Reuses the range cache used by fetch_navi_large_scene. Every source image and
annotation must match the local capture before its scan/depth/mask is accepted.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from fetch_navi_large_scene import RangeReader, URL


def digest(data):
    return hashlib.sha256(data).hexdigest()


def safe_parts(name):
    parts = PurePosixPath(name).parts
    if not parts or any(p in ('.', '..') or '\\' in p or ':' in p for p in parts):
        raise ValueError('Unsafe archive path: ' + name)
    return parts


def fetch(source, output, cache, max_mib=512, workers=4):
    source, output = Path(source), Path(output)
    scenes = {p.name: json.loads((p / 'annotations.json').read_text())
              for p in sorted(source.glob('multiview-*')) if p.is_dir()}
    if not scenes:
        raise ValueError('No multiview annotations found')
    expected = {}
    for scene, records in scenes.items():
        names = [record['filename'] for record in records]
        if not names or len(set(names)) != len(names):
            raise ValueError('Empty/duplicate annotation filenames')
        for name in names:
            if len(safe_parts(name)) != 1:
                raise ValueError('Unsafe image filename')
            stem = Path(name).stem + '.png'
            for kind, filename in [('images', name), ('depth', stem), ('masks', stem)]:
                expected[f'{scene}/{kind}/{filename}'] = None
        expected[f'{scene}/annotations.json'] = None
    output.mkdir(parents=True, exist_ok=False)
    reader = RangeReader(URL, Path(cache), max_mib * 1024**2, workers)
    report = dict(url=URL, etag=reader.etag, archive_bytes=reader.total_bytes,
                  object_id=source.name, source=str(source.resolve()),
                  scenes={key: len(value) for key, value in scenes.items()},
                  files={}, verified_images={}, complete=False)
    scan = f'3d_scan/{source.name}.obj'
    try:
        with tarfile.open(fileobj=reader, mode='r|gz') as archive:
            for member in archive:
                if not member.isfile():
                    continue
                parts = safe_parts(member.name)
                if len(parts) < 4 or parts[0] != 'navi_v1.5' or parts[1] != source.name:
                    continue
                relative = '/'.join(parts[2:])
                selected_scan = parts[2] == '3d_scan' and Path(parts[-1]).suffix.lower() in (
                    '.obj', '.mtl', '.jpg', '.png', '.glb')
                if relative not in expected and not selected_scan:
                    continue
                if member.size > 128 * 1024**2:
                    raise ValueError('Unexpectedly large ground-truth file')
                payload = archive.extractfile(member).read()
                if len(payload) != member.size:
                    raise ValueError('Truncated archive member')
                checksum = digest(payload)
                if len(parts) == 5 and parts[3] == 'images':
                    local = source / Path(*parts[2:])
                    if digest(local.read_bytes()) != checksum:
                        raise ValueError('Archive/local image mismatch: ' + relative)
                    report['verified_images'][relative] = checksum
                else:
                    if parts[-1] == 'annotations.json' and json.loads(payload) != scenes[parts[2]]:
                        raise ValueError('Archive/local annotation mismatch: ' + relative)
                    target = output / Path(*parts[2:])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(payload)
                    report['files'][relative] = dict(bytes=len(payload), sha256=checksum)
                    print('EXTRACT', relative, member.size, flush=True)
                if relative in expected:
                    expected[relative] = checksum
                if all(expected.values()) and scan in report['files']:
                    report['complete'] = True
                    break
    finally:
        reader.close()
        report['consumed_prefix_bytes'] = reader.position
        report['missing'] = [key for key, value in expected.items() if value is None]
        report['scan_present'] = scan in report['files']
        (output / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['complete']:
        raise RuntimeError('Incomplete NAVI ground truth; see manifest.json')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-object', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--max-mib', type=int, default=512)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.max_mib <= 0 or args.workers <= 0:
        parser.error('Budget and worker count must be positive')
    result = fetch(args.source_object, args.output, args.cache, args.max_mib, args.workers)
    print('COMPLETE', result['scenes'], result['consumed_prefix_bytes'], flush=True)


if __name__ == '__main__':
    main()
