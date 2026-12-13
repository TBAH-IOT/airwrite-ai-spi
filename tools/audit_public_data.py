import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

from airwrite.data import CLASSES


def audit_public(root):
    root=Path(root)
    counts=Counter({c:0 for c in CLASSES})
    source_letters=Counter()
    hashes=set()
    errors=[]
    manifest=root/'public_train.jsonl'
    records=[json.loads(line) for line in manifest.read_text(encoding='utf-8').splitlines() if line]
    for row in records:
        try:
            label,letter=row['label'],row['source_letter']
            if label not in CLASSES or row['source']!='kaggle' or row['split']!='train':
                raise ValueError('Invalid source/class/split')
            if (label=='UNKNOWN') != (letter not in ('S','G','R','T')):
                raise ValueError('Negative/positive label mismatch')
            if label!='UNKNOWN' and label!=letter: raise ValueError('Source letter mismatch')
            if row['normalization_version']!='public-glyph-fit-v2': raise ValueError('Old normalization')
            png=root/row['path']
            if hashlib.sha256(png.read_bytes()).hexdigest()!=row['sha256']: raise ValueError('PNG hash mismatch')
            sidecar=json.loads(png.with_suffix('.json').read_text(encoding='utf-8'))
            if sidecar!=row: raise ValueError('Manifest and sidecar differ')
            with Image.open(png) as image:
                if image.size!=(224,224) or image.mode!='L': raise ValueError('Invalid image shape/mode')
                bbox=image.point(lambda p:255 if p>30 else 0).getbbox()
                if bbox is None or max(bbox[2]-bbox[0],bbox[3]-bbox[1])<160:
                    raise ValueError('Glyph was not scaled to the expected size')
                raster_hash=hashlib.sha256(image.tobytes()).hexdigest()
                if raster_hash!=row['raster_sha256']: raise ValueError('Raster hash mismatch')
            if raster_hash in hashes: raise ValueError('Duplicate raster')
            hashes.add(raster_hash)
            counts[label]+=1
            source_letters[letter]+=1
        except (OSError,ValueError,KeyError,TypeError) as error:
            errors.append({'id':row.get('id'),'error':str(error)})
    report={'valid_samples':sum(counts.values()),'counts':dict(counts),'unique_rasters':len(hashes),
            'source_letter_counts':dict(sorted(source_letters.items())),'errors':errors,'training_only':True}
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/public/kaggle_az')
    p.add_argument('--output',default='reports/public_audit.json')
    a=p.parse_args()
    result=audit_public(a.data)
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    Path(a.output).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))
    raise SystemExit(1 if result['errors'] else 0)


if __name__=='__main__': main()
