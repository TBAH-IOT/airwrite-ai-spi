"""Build a reproducible, deduplicated five-class subset from the public A-Z CSV.

Reads exactly ONE CSV member of the official ZIP; never extracts paths from it.
The public data is always marked training-only; it is not air-writing validation.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from airwrite.data import CLASSES
from airwrite.images import RENDER_VERSION,normalize_external

DATASET_REF="sachinpatel21/az-handwritten-alphabets-in-csv-format"
SOURCE_URL=f"https://www.kaggle.com/datasets/{DATASET_REF}"


def digest_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
    return digest.hexdigest()


def quotas(count):
    result={letter:count for letter in ("S","G","R","T")}
    other=[chr(65+i) for i in range(26) if chr(65+i) not in result]
    for i,letter in enumerate(other): result[letter]=count//len(other)+(i<count%len(other))
    return result


def prepare(archive,output,count=1000,seed=42,metadata_snapshot=None):
    if count < 22: raise ValueError("Use >=22 samples/class to cover all 22 negative letters")
    output=Path(output)
    if (output/"public_train.jsonl").exists():
        raise FileExistsError("Output already prepared; use a new output folder to preserve the existing dataset")
    required=quotas(count)
    reservoirs={letter:[] for letter in required}
    seen=Counter()
    rng=random.Random(seed)
    rows=0
    with zipfile.ZipFile(archive) as zipped:
        members=sorted((m for m in zipped.infolist() if m.filename.lower().endswith(".csv")),
                       key=lambda m:(m.filename.count("/"),m.filename))
        if not members: raise ValueError("No CSV in ZIP")
        member=members[0]
        with zipped.open(member) as binary,io.TextIOWrapper(binary,encoding="utf-8-sig",newline="") as stream:
            for row_number,line in enumerate(stream):
                label_text,separator,pixel_text=line.strip().partition(",")
                try: numeric_label=int(label_text)
                except ValueError:
                    if row_number==0: continue
                    raise ValueError(f"Invalid label on source row {row_number}")
                if not separator or not 0<=numeric_label<26 or pixel_text.count(",")!=783:
                    raise ValueError(f"Invalid CSV schema on source row {row_number}")
                letter=chr(65+numeric_label)
                rows+=1
                seen[letter]+=1
                capacity=required[letter]*3
                bucket=reservoirs[letter]
                index=len(bucket) if len(bucket)<capacity else rng.randrange(seen[letter])
                if index>=capacity: continue
                pixels=np.fromstring(pixel_text,dtype=np.int16,sep=",")
                if pixels.size!=784 or pixels.min()<0 or pixels.max()>255:
                    raise ValueError(f"Invalid pixel on source row {row_number}")
                item=(row_number,pixels.astype(np.uint8).reshape(28,28))
                if len(bucket)<capacity: bucket.append(item)
                else: bucket[index]=item
                if rows%50000==0: print("Scanned rows",rows,flush=True)
    print("Scanned total rows",rows,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    used=set()
    selected=Counter()
    dataset_counts=Counter({label:0 for label in CLASSES})
    records=[]
    previews={label:[] for label in CLASSES}
    # Target letters take priority if an ambiguous raster also appears in a negative class.
    letters=list("SGRT")+sorted(letter for letter in required if letter not in "SGRT")
    for letter in letters:
        items=reservoirs[letter]
        rng.shuffle(items)
        label=letter if letter in "SGRT" else "UNKNOWN"
        for row_number,pixels in items:
            image=normalize_external(Image.fromarray(pixels))
            raster_hash=hashlib.sha256(image.tobytes()).hexdigest()
            if not image.getbbox() or raster_hash in used: continue
            used.add(raster_hash)
            sample_id=f"az-v5-row-{row_number:07d}"
            folder=output/label
            folder.mkdir(exist_ok=True)
            path=folder/f"{sample_id}.png"
            if path.exists(): raise FileExistsError(path)
            image.save(path)
            metadata={"schema_version":"airwrite-public-v1","id":sample_id,"label":label,
                      "writer":"public-unknown-writer","writer_known":False,"session":"kaggle-v5",
                      "source":"kaggle","synthetic":False,"split":"train",
                      "source_dataset":DATASET_REF,"source_version":5,"source_row":row_number,
                      "source_letter":letter,"source_numeric_label":ord(letter)-65,
                      "original_size":[28,28],"render_version":RENDER_VERSION,
                      "normalization_version":"public-glyph-fit-v2",
                      "path":f"{label}/{path.name}","sha256":digest_file(path),
                      "raster_sha256":raster_hash}
            path.with_suffix(".json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
            records.append(metadata)
            selected[letter]+=1
            dataset_counts[label]+=1
            if len(previews[label])<10 and (label!="UNKNOWN" or letter not in {p[1] for p in previews[label]}):
                previews[label].append((image,letter))
            if selected[letter]>=required[letter]: break
        if selected[letter]!=required[letter]:
            raise ValueError(f"Not enough unique {letter} samples; increase reservoir capacity")
    if any(dataset_counts[label]!=count for label in CLASSES): raise ValueError("Class counts mismatch")
    records.sort(key=lambda r:(r["label"],r["id"]))
    (output/"public_train.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records),encoding="utf-8")
    source_metadata=None
    if metadata_snapshot:
        search=json.loads(Path(metadata_snapshot).read_text(encoding="utf-8"))
        source_metadata=next(item for item in search if item["ref"]==DATASET_REF)
        (output/"source_metadata.json").write_text(json.dumps(source_metadata,indent=2),encoding="utf-8")
    report={"source_url":SOURCE_URL,"dataset_ref":DATASET_REF,"dataset_version":5,
            "license_as_reported_by_kaggle":source_metadata.get("licenseName") if source_metadata else None,
            "downloaded_at_utc":datetime.now(timezone.utc).isoformat(),"archive_sha256":digest_file(archive),
            "archive_bytes":Path(archive).stat().st_size,"csv_member_used":member.filename,
            "csv_members_present":len(members),"source_rows":rows,"source_letter_counts":dict(sorted(seen.items())),
            "selected_original_letters":dict(sorted(selected.items())),"class_counts":dict(dataset_counts),
            "unique_rasters":len(used),"seed":seed,"training_only":True,
            "normalization":"white strokes on black, crop nonzero bbox, preserve aspect, fit 176 in 224",
            "normalization_version":"public-glyph-fit-v2",
            "note":"Different from finger trajectories. Evaluate deployment on independently collected air-writing."}
    (output/"dataset_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    sheet=Image.new("RGB",(1040,620),(20,25,35))
    draw=ImageDraw.Draw(sheet)
    for row,label in enumerate(CLASSES):
        draw.text((12,12+row*122),label,fill="white")
        for col,(image,letter) in enumerate(previews[label]):
            sheet.paste(image.resize((88,88)).convert("RGB"),(76+col*95,10+row*122))
            draw.text((79+col*95,100+row*122),letter,fill=(160,200,220))
    sheet.save(output/"contact_sheet.png")
    print(json.dumps(report,indent=2),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--archive",required=True)
    p.add_argument("--output",default="data/public/kaggle_az")
    p.add_argument("--count-per-class",type=int,default=1000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--metadata-snapshot")
    a=p.parse_args()
    prepare(a.archive,a.output,a.count_per_class,a.seed,a.metadata_snapshot)


if __name__=="__main__": main()
