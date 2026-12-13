"""Verify the checked-in classifiers and downloaded Hand Landmarker, without ML imports."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',default='models/assets_manifest.json')
    parser.add_argument('--skip-downloads',action='store_true',help='Check only assets included in Git')
    args=parser.parse_args()
    manifest=json.loads(Path(args.manifest).read_text(encoding='utf-8'))
    failures=[]
    for item in manifest['assets']:
        if args.skip_downloads and not item['included_in_git']:continue
        path=Path(item['path'])
        if not path.is_file():
            print(f'MISSING {path}')
            failures.append(str(path))
            continue
        data=path.read_bytes()
        if item.get('normalization')=='lf':data=data.replace(b'\r\n',b'\n')
        actual=hashlib.sha256(data).hexdigest()
        ok=actual==item['sha256'] and len(data)==item['bytes']
        print(f'{"OK" if ok else "MISMATCH"} {path}')
        if not ok:failures.append(str(path))
    if failures:
        raise SystemExit('Model assets missing or changed. Download the hand model with tools/download_hand_model.py; keep classifier/calibration pairs together.')
    print('All selected model assets verified.')


if __name__=='__main__':main()
