"""Convert OnSeMiRo tr2 v1 YOLO box ZIP to split, reproducible 5-class data."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from PIL import Image
import yaml

TARGET = ["pet_bottle", "glass", "plastic_film", "paper", "can"]
MAPPING = {"PET":0, "GLASS":1, "VINYLE":2, "PAPER":3, "CAN":4, "IRON":None, "PLA":None}
SPLITS = ["train", "val", "test"]
RATIOS = [0.80, 0.10, 0.10]

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def read_boxes(data, names, width, height):
    mapped, counts, clipped = [], Counter(), []
    for n, line in enumerate(data.decode("utf-8-sig").splitlines(),1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields)!=5:
            raise ValueError("not detection bbox TXT")
        cls = int(fields[0])
        assert 0<=cls<len(names)
        x,y,w,h = [float(s) for s in fields[1:]]
        if not all(math.isfinite(t) for t in (x,y,w,h)) or min(w,h)<=0:
            raise ValueError("invalid box")
        rect = [x-w/2, y-h/2, x+w/2, y+h/2]
        over = max(-rect[0]*width,-rect[1]*height,(rect[2]-1)*width,(rect[3]-1)*height)
        if over>1.000001:
            raise ValueError("exceeds boundary by > 1 pixel")
        cid = MAPPING[names[cls]]
        counts[names[cls]] += 1
        if cid is None:
            continue
        coords = fields[1:]
        if over>1e-6:
            a,b,c,d = [min(1.,max(0.,v)) for v in rect]
            if a>=c or b>=d:
                raise ValueError("degenerate clipped box")
            coords = [str(v) for v in ((a+c)/2, (b+d)/2,c-a,d-b)]
            clipped.append({"line":n,"max_overflow_pixels":round(over,6)})
        mapped.append(" ".join([str(cid)]+coords))
    return tuple(sorted(set(mapped))), counts, clipped

def assign(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    def vector(items):
        v=[len(items),0,0,0,0,0,0]
        for r in items:
            if not r["boxes"]:
                v[-1]+=1
            for t in r["boxes"]:
                v[1+int(t.split()[0])]+=1
        return v
    total = vector(rows)
    rng=random.Random(42)
    order=list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g:-len(groups[g]))
    assigned={s:[0]*len(total) for s in SPLITS}
    for g in order:
        delta=vector(groups[g])
        def cost(i):
            return sum(((assigned[SPLITS[i]][k]+v-RATIOS[i]*total[k])**2 -
                        (assigned[SPLITS[i]][k]-RATIOS[i]*total[k])**2) /
                       max(1,RATIOS[i]*total[k]*max(1,total[k]))
                       for k,v in enumerate(delta))
        split=SPLITS[min(range(3),key=cost)]
        assigned[split]=[x+y for x,y in zip(assigned[split],delta)]
        for r in groups[g]:
            r["split"]=split
    return groups

def main():
    p=argparse.ArgumentParser()
    p.add_argument("zip_path",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args(); out=a.output.resolve()
    rows, skipped, clips = [], [], []
    counts=Counter()
    with zipfile.ZipFile(a.zip_path) as z:
        cfg=yaml.safe_load(z.read("data.yaml"))
        names=cfg["names"]
        if isinstance(names,dict):
            names=[names[i] for i in range(len(names))]
        assert len(names)==len(MAPPING) and set(names)==set(MAPPING)
        assert len(z.namelist())==len(set(z.namelist()))
        files=sorted([v for v in z.infolist() if v.filename.startswith("train/images/") and v.filename.lower().endswith(".jpg")],key=lambda t:t.filename)
        parents={}
        def root(g):
            while parents[g]!=g:
                parents[g]=parents[parents[g]]
                g=parents[g]
            return g
        seen=defaultdict(list)
        for entry in files:
            key=entry.filename
            stem=PurePosixPath(key).stem
            group_match=re.fullmatch(r"(\d+_X\d+_C\d+_\d+)_(?:\d+_)+jpg\.rf\.[\da-f]+",stem)
            if not group_match:
                raise ValueError("Unexpected capture filename "+stem)
            group=group_match.group(1)
            parents.setdefault(group,group)
            lab=key.replace("/images/","/labels/")[:-4]+".txt"
            with z.open(entry) as f, Image.open(f) as img:
                orient=img.getexif().get(274,1); width,height=img.size
                assert img.format=="JPEG"
            if orient!=1:
                skipped.append({"source_image":key,"reason":f"EXIF {orient} needs review"})
                continue
            try:
                boxes, boxcounts, clipped=read_boxes(z.read(lab),names,width,height)
            except ValueError as e:
                raise ValueError(f"{lab}: {e}") from e
            counts.update(boxcounts)
            clips.extend(dict(source_image=key,**c) for c in clipped)
            r={"source_image":key,"source_label":lab,"stem":stem,"group_id":group,"boxes":boxes}
            candidates=seen[entry.CRC,entry.file_size]
            twin=next((prev for prev in candidates if digest(z.read(prev["source_image"]))==digest(z.read(key))),None)
            if twin:
                if twin["boxes"]!=boxes:
                    raise ValueError("Conflicting labels for identical images")
                parents[root(group)]=root(twin["group_id"])
                skipped.append({"source_image":key,"reason":"byte duplicate of "+twin["source_image"]})
                continue
            candidates.append(r)
            rows.append(r)
        for r in rows:
            r["group_id"]=root(r["group_id"])
        groups=assign(rows)
        print("Prescan:",len(files),len(rows),len(groups),dict(counts),"clipped",len(clips),"held",len(skipped),flush=True)
        out.mkdir(parents=True,exist_ok=False)
        report=out/"audit"
        report.mkdir()
        for s in SPLITS:
            for kind in ["images","labels"]:
                (out/kind/s).mkdir(parents=True)
        write_csv(report/"excluded.csv",["source_image","reason"],skipped)
        write_csv(report/"boundary_fixes.csv",["source_image","line","max_overflow_pixels"],clips)
        manifest=[]; metrics=defaultdict(Counter)
        for i,r in enumerate(rows,1):
            key, lab, stem, group, split=(r[k] for k in ("source_image","source_label","stem","group_id","split"))
            image=f"images/{split}/{stem}.jpg"
            label=f"labels/{split}/{stem}.txt"
            raw=z.read(key)
            assert raw.startswith(b"\xff\xd8") and raw.endswith(b"\xff\xd9")
            imagehash=digest(raw)
            (out/image).write_bytes(raw)
            texts=r["boxes"]
            (out/label).write_bytes("".join(t+"\n" for t in texts).encode("ascii"))
            manifest.append(dict(source_image=key,source_label=lab,image=image,label=label,split=split,group_id=group,image_sha256=imagehash))
            m=metrics[split];m["images"]+=1
            if not texts: m["background"]+=1
            for t in texts: m[TARGET[int(t.split()[0])]]+=1
            if i%1000==0: print("Written",i,flush=True)
        write_csv(report/"manifest.csv",list(manifest[0]),manifest)
        for s in SPLITS:
            for c in TARGET: assert metrics[s][c]>0
        (out/"data.yaml").write_text(yaml.safe_dump(dict(train="images/train",val="images/val",test="images/test",nc=5,names=TARGET),sort_keys=False),encoding="utf-8")
        (out/"ATTRIBUTION.txt").write_text("OnSeMiRo / tr2 v1, Roboflow Universe.\nhttps://universe.roboflow.com/onsemiro/tr2-afvax/dataset/1\nCC BY 4.0: https://creativecommons.org/licenses/by/4.0/\nChanges: five target classes, class IDs remapped, IRON/PLA boxes removed, capture-group split, subpixel boundary clipping as recorded in audit/boundary_fixes.csv. JPEGs are copied unchanged.\n",encoding="utf-8")
        summary=dict(source="onsemiro/tr2-afvax/1",original_images=len(files),source_boxes=dict(counts),excluded_images=len(skipped),groups=len(groups),seed=42,output_images=len(rows),boundary_fixes=len(clips),splits=metrics,target_names=TARGET,map50=None)
        (report/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
