"""Extend capture groups with perceptually close full images and verify exported bytes."""
import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn
from convert_actual import assign, write_csv, TARGET, SPLITS

def signature(args):
    out,row=args
    raw=(out/row["image"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row["image_sha256"]:
        raise ValueError(row["image"])
    from io import BytesIO
    with Image.open(BytesIO(raw)) as im:
        im.draft("RGB",(72,72))
        im.load()
        thumb=im.convert("RGB").resize((8,8),Image.Resampling.BILINEAR)
        color=np.asarray(thumb).astype(np.int16)
        gray=np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS)).astype(float)
    lo=dctn(gray,type=2,norm="ortho")[:8,:8].flatten()[1:]
    val=int.from_bytes(np.packbits(lo>np.median(lo)).tobytes(),"big")>>1
    return val,color

def main():
    out=Path(sys.argv[1]).resolve(); audit=out/"audit"
    previous=json.loads((audit/"summary.json").read_text(encoding="utf-8"))
    if "grouping_method" in previous:
        print("Perceptual grouping already completed for this dataset.")
        return
    with (audit/"manifest.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    orig_fields=list(rows[0])
    input_groups=[r["group_id"] for r in rows]
    parent={g:g for g in input_groups}
    def root(g):
        while parent[g]!=g:
            parent[g]=parent[parent[g]]
            g=parent[g]
        return g
    print("Hash and decode all images",flush=True)
    with ThreadPoolExecutor(8) as pool:
        sig=list(pool.map(signature,((out,r) for r in rows)))
    buckets=defaultdict(list)
    links=[]; cross=0
    for i,(h,color) in enumerate(sig):
        keys=[(j,(h>>(j*13))&8191) for j in range(5)]
        for k in sorted(set(itertools.chain.from_iterable(buckets[key] for key in keys))):
            dist=(h^sig[k][0]).bit_count()
            if dist>4: continue
            err=float(abs(color-sig[k][1]).mean())
            if err>10: continue
            gi,gk=root(input_groups[i]),root(input_groups[k])
            if gi==gk: continue
            parent[max(gi,gk)]=min(gi,gk)
            if rows[i]["split"]!=rows[k]["split"]: cross+=1
            links.append(dict(a=rows[k]["source_image"],b=rows[i]["source_image"],phash_distance=dist,mean_thumbnail_color_difference=round(err,3)))
        for key in keys: buckets[key].append(i)
    print("Additional edges",len(links),"cross previous",cross,flush=True)
    for r,g in zip(rows,input_groups):
        r["group_id"]=root(g)
        r["boxes"]=(out/r["label"]).read_text(encoding="ascii").splitlines()
        r["old_split"]=r["split"]
    groups=assign(rows)
    print("FINAL groups/largest",len(groups),max(map(len,groups.values())),flush=True)
    metrics=defaultdict(Counter); images_per_class=defaultdict(Counter)
    for r in rows:
        split=r["split"]
        if split != r["old_split"]:
            for field,kind in [("image","images"),("label","labels")]:
                src=out/r[field]; dst=out/kind/split/src.name
                assert dst.parent.parent==out/kind and not dst.exists()
                src.rename(dst)
                r[field]=dst.relative_to(out).as_posix()
        metrics[split]["images"]+=1
        cls=[TARGET[int(line.split()[0])] for line in r.pop("boxes")]
        metrics[split]["background"]+=not cls
        metrics[split].update(cls)
        images_per_class[split].update(set(cls))
        r.pop("old_split")
    for split in SPLITS:
        assert all(metrics[split][c]>0 for c in TARGET)
    write_csv(audit/"manifest.csv",orig_fields,rows)
    write_csv(audit/"near_duplicate_group_edges.csv",["a","b","phash_distance","mean_thumbnail_color_difference"],links)
    summary=json.loads((audit/"summary.json").read_text())
    summary.update(groups=len(groups),splits=metrics,class_images=images_per_class,capture_groups_before_phash=len(set(input_groups)),group_edges_added=len(links),largest_group=max(map(len,groups.values())),grouping_method="capture ID (first four underscore-separated tokens) + 63-bit pHash Hamming <=4 and RGB 8x8 thumbnail mean absolute channel difference <=10",output_image_sha256_verified=len(rows))
    (audit/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
