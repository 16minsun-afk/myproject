"""Assemble a balanced six-class YOLO dataset from reviewed, remapped source manifests."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HERE = PROJECT_ROOT / "six5000"
NAMES = ["pet_bottle", "glass", "plastic_film", "paper", "can", "plastic_other"]
BASE = PROJECT_ROOT / "datasets" / "recycling6"
BASE_SOURCE = "onsemiro/tr2-afvax/1"
SPLITS = {"valid": "val", "validation": "val", "training": "train", "testing": "test"}
RF_SUFFIX = re.compile(r"(?i)(?:\.(?:rf|rfd)\.[a-z0-9_-]+|[._]rf_[a-f0-9]{12,}).*$")
JPEG = {".jpg", ".jpeg", ".jfif"}
cv2.setNumThreads(1)


def resolve_path(value, parent):
    # Parents are absolute already. Avoid resolving every source image twice on Windows.
    return Path(os.path.abspath(parent / value)) if value else None


def origin_name(name):
    stem = Path(name.replace("\\", "/")).name
    stem = RF_SUFFIX.sub("", stem)
    stem = re.sub(r"(?i)([._](jpe?g|png|webp|bmp))+$", "", stem)
    return stem.lower().strip()


@dataclass(frozen=True, slots=True)
class Row:
    source: str
    image: Path
    label: Path | None
    split: str
    origin: str
    namespace: str
    group: str
    url: str
    license: str
    original: bool
    expected_sha: str
    variant: str = "unspecified"
    expected_label_sha: str = ""

    @property
    def identity(self):
        return self.namespace, self.origin

    @property
    def capture(self):
        return (self.namespace, self.group) if self.group else None


def read_sources(base, manifests, excluded=()):
    rows = []
    with (base / "audit/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(Row(BASE_SOURCE, resolve_path(r["image"], base), resolve_path(r["label"], base),
                            r["split"], origin_name(r["source_image"]), BASE_SOURCE, r["group_id"],
                            "https://universe.roboflow.com/onsemiro/tr2-afvax/dataset/1",
                            "CC BY 4.0", True, r["image_sha256"], "reviewed_base_export", r["label_sha256"]))
    for manifest in manifests:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            required = {"source", "split", "image", "label", "origin", "license", "source_url"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(f"{manifest}: missing columns {sorted(missing)}")
            for line, r in enumerate(reader, 2):
                source = r["source"].strip()
                if source in excluded:
                    continue
                split = r["split"].lower().strip()
                split = SPLITS.get(split, split)
                if not source or not r["license"].strip() or not r["source_url"].strip():
                    raise ValueError(f"{manifest}:{line}: missing source, license or attribution")
                if split not in {"train", "val", "test"}:
                    raise ValueError(f"{manifest}:{line}: unexpected split {split!r}")
                image = resolve_path(r["image"].strip(), manifest.parent)
                if image is None or not image.is_file():
                    raise FileNotFoundError(f"{manifest}:{line}: missing {image}")
                origin = origin_name(r["origin"])
                variant = r.get("variant") or "unspecified"
                if not origin.strip(" -_."):
                    if split == "train":
                        variant = "missing_upstream_origin"
                    # Some held-out originals arrive named only '_jpg.rf.…jpg'. Keep their
                    # pixels in the quarantine even though their original name was lost.
                    origin = "anonymous-file-" + (r.get("sha256") or image.name)
                group = r.get("group", "").strip()
                namespace = r.get("origin_namespace") or source
                tr2 = re.fullmatch(r"(\d{1,3})[_-]x(\d{3})[_-]c(\d{3})[_-](\d{3,4})[_-](\d+)", origin)
                if tr2:
                    material, x, c, scene, take = tr2.groups()
                    namespace = BASE_SOURCE
                    group = f"tr2/{material}_X{x}_C{c}_{scene}"
                    origin = f"{material}_x{x}_c{c}_{scene}_{take}"
                elif not group and re.fullmatch(r"(?i)[_-]*(?:(?:img|dsc|frame|image|photo|can|bottle|glass)[_-]*)?\d+[_-]*", origin):
                    namespace = source
                rows.append(Row(source, image, resolve_path(r["label"].strip(), manifest.parent), split,
                                origin, namespace, group, r["source_url"].strip(), r["license"].strip(),
                                r.get("variant", "").lower() != "augmented", r.get("sha256", "").lower(),
                                variant, r.get("label_sha256", "").lower()))
    return rows


FLIP = np.ones(8, dtype=np.float32)
FLIP[1::2] = -1
SIGNS = np.array([np.ones((8, 8)), np.broadcast_to(FLIP, (8, 8)),
                  np.broadcast_to(FLIP[:, None], (8, 8)), FLIP * FLIP[:, None]], dtype=np.float32)


@dataclass(slots=True)
class Fingerprint:
    sha: str
    hashes: tuple
    thumb: np.ndarray


def decode_fp(row):
    return Fingerprint(row[0], tuple(int.from_bytes(x, "big") for x in np.frombuffer(row[1], dtype="V8")),
                       np.frombuffer(row[2], dtype=np.uint8).reshape(12, 12, 3))


def compute_fp(record):
    path, size, mtime = record
    data = Path(path).read_bytes()
    flags = cv2.IMREAD_REDUCED_COLOR_4 if Path(path).suffix.lower() in JPEG else cv2.IMREAD_COLOR
    color = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flags | cv2.IMREAD_IGNORE_ORIENTATION)
    if color is None:
        raise ValueError(f"Cannot decode source image {path}")
    small = cv2.resize(color, (32, 32), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8]
    transforms = np.concatenate((dct * SIGNS, dct.T * SIGNS)).reshape(8, 64)
    threshold = np.median(transforms[:, 1:], axis=1)[:, None]
    packed = np.packbits(transforms > threshold, axis=1).tobytes()
    thumb = cv2.resize(color, (12, 12), interpolation=cv2.INTER_AREA).tobytes()
    return path, size, mtime, hashlib.sha256(data).hexdigest(), packed, thumb


def fingerprints(rows, cache, workers):
    cache.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted({r.image for r in rows})
    keys = {}
    for p in paths:
        stat = p.stat()
        keys[str(p)] = (stat.st_size, stat.st_mtime_ns)
    out = {}
    with sqlite3.connect(cache, timeout=120) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS fp_v2(path TEXT PRIMARY KEY,size INTEGER,mtime INTEGER,"
                   "sha TEXT,phashes BLOB,thumb BLOB)")
        for path, size, mtime, sha, hashes, thumb in db.execute("SELECT * FROM fp_v2"):
            if keys.get(path) == (size, mtime):
                out[Path(path)] = decode_fp((sha, hashes, thumb))
        pending = [(str(p), *keys[str(p)]) for p in paths if p not in out]
        print(f"Image fingerprints: {len(out):,} cached, {len(pending):,} to compute", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for start in range(0, len(pending), 512):
                batch = list(pool.map(compute_fp, pending[start:start + 512]))
                db.executemany("INSERT OR REPLACE INTO fp_v2 VALUES (?,?,?,?,?,?)", batch)
                db.commit()
                for path, _, _, sha, hashes, thumb in batch:
                    out[Path(path)] = decode_fp((sha, hashes, thumb))
                if (start // 512) % 10 == 9 or start + 512 >= len(pending):
                    print(f"Hashed {min(start+512,len(pending)):,}/{len(pending):,}", flush=True)
    for r in rows:
        if r.expected_sha and out[r.image].sha.lower() != r.expected_sha.lower():
            raise ValueError(f"Source SHA256 mismatch: {r.image}")
    return out


def oriented_thumb(original, idx):
    thumb = original.transpose(1, 0, 2) if idx >= 4 else original
    if idx % 4 & 1:
        thumb = thumb[:, ::-1]
    if idx % 4 & 2:
        thumb = thumb[::-1]
    return thumb


class MatchIndex:
    """Five independent bit partitions guarantee a probe hit within four Hamming bits."""
    def __init__(self):
        self.identities = set()
        self.groups = set()
        self.shas = set()
        self.normal = []
        self.buckets = [defaultdict(list) for _ in range(5)]

    def add(self, row, fp):
        self.identities.add(row.identity)
        if row.capture is not None:
            self.groups.add(row.capture)
        if fp.sha in self.shas:
            return
        self.shas.add(fp.sha)
        idx = len(self.normal)
        self.normal.append(fp)
        value = fp.hashes[0]
        for k, buckets in enumerate(self.buckets):
            buckets[(value >> (13*k)) & 8191].append(idx)

    def match(self, row, fp, quarantine=False):
        if row.identity in self.identities:
            return "origin"
        if quarantine and row.capture is not None and row.capture in self.groups:
            return "group"
        if fp.sha in self.shas:
            return "sha256"
        for trans, value in enumerate(fp.hashes):
            candidates = set()
            for k, buckets in enumerate(self.buckets):
                candidates.update(buckets.get((value >> (13*k)) & 8191, ()))
            for i in candidates:
                ref = self.normal[i]
                if (value ^ ref.hashes[0]).bit_count() > 4:
                    continue
                # Require pixel appearance to agree; distinct objects on plain backgrounds
                # can otherwise have identical perceptual hashes.
                delta = cv2.norm(oriented_thumb(fp.thumb, trans), ref.thumb, cv2.NORM_L1)
                if delta / fp.thumb.size <= 9:
                    return "near_image"
        return None


def annotations(row):
    if row.label is None or not row.label.is_file():
        raise ValueError(f"Missing full remapped YOLO label: {row.image}")
    raw = row.label.read_bytes()
    if row.expected_label_sha and hashlib.sha256(raw).hexdigest() != row.expected_label_sha:
        raise ValueError(f"Source label SHA256 mismatch: {row.label}")
    boxes = []
    for line, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not text.strip():
            continue
        parts = text.split()
        if len(parts) != 5:
            raise ValueError(f"{row.label}:{line} expected YOLO detection label")
        idx = int(parts[0])
        coords = np.asarray(parts[1:], dtype=float)
        x,y,w,h = coords
        if not 0 <= idx < len(NAMES) or not np.isfinite(coords).all() or min(w,h) <= 0:
            raise ValueError(f"{row.label}:{line}: invalid class or geometry")
        if min(x-w/2,y-h/2) < -0.001 or max(x+w/2,y+h/2) > 1.001:
            raise ValueError(f"{row.label}:{line}: non-normalized bounding box")
        boxes.append(idx)
    return boxes


@dataclass(slots=True)
class Example:
    row: Row
    mask: int
    boxes: tuple


def example(row):
    labels = tuple(annotations(row))
    return Example(row, sum(1 << i for i in set(labels)), labels)


def priority(row, seed):
    token = f"{seed}\0{row.source}\0{row.origin}\0{row.image.name}".encode()
    return hashlib.blake2b(token, digest_size=12).digest()


def counts(records):
    positives = [0] * len(NAMES)
    boxes = [0] * len(NAMES)
    backgrounds = both = 0
    for ex in records:
        for idx in set(ex.boxes):
            positives[idx] += 1
        for idx in ex.boxes:
            boxes[idx] += 1
        backgrounds += not ex.mask
        both += ex.mask & 17 == 17
    capture_groups = Counter(ex.row.capture for ex in records if ex.row.capture)
    return {"images": len(records), "positive_images": dict(zip(NAMES, positives)),
            "boxes": dict(zip(NAMES, boxes)), "background_images": backgrounds,
            "pet_bottle_and_can_images": both,
            "images_with_known_capture_group":sum(capture_groups.values()),"known_capture_groups":len(capture_groups),
            "publisher_variant": dict(Counter(ex.row.variant for ex in records))}


def select_masks(base, pools, target):
    base_counts = np.array(list(counts(base)["positive_images"].values()))
    masks = sorted(pools)
    if not masks:
        return {}
    incidence = np.array([[bool(m & (1 << idx)) for m in masks] for idx in range(len(NAMES))],
                         dtype=np.float64)
    capacity = np.array([len(pools[m]) for m in masks])
    need = np.minimum(np.maximum(0, target - base_counts), incidence @ capacity)
    upper = np.full(len(NAMES), np.inf)
    # Minimize the number of images at an exact class quota, favouring multi-object scenes.
    for exact in (True, False):
        # A co-occurring bottle and can addresses a deployment failure mode.
        # Break ties in its favour without distorting quotas or total sample size.
        joint_bonus = np.array([1 if m & 17 == 17 else 0 for m in masks]) / (2 * (capacity.sum() + 1))
        cost = np.ones(len(masks)) - joint_bonus if exact else incidence.sum(axis=0) + (1 - joint_bonus) / (capacity.sum() + 1)
        solution = milp(cost, integrality=np.ones(len(masks)), bounds=Bounds(0, capacity),
                        constraints=LinearConstraint(incidence, need, need if exact else upper))
        if solution.success:
            picked = np.rint(solution.x).astype(int)
            assert np.all(picked >= 0) and np.all(picked <= capacity)
            assert np.all(incidence @ picked >= need)
            return dict(zip(masks, picked))
    raise RuntimeError("Integer photo selection failed: " + solution.message)


def diverse_prefix(pool, limit, rng):
    # Alternate contributors inside each label combination. Order within a source is seeded.
    queues = defaultdict(deque)
    for ex in pool:
        queues[ex.row.source].append(ex)
    keys = sorted(queues)
    rng.shuffle(keys)
    active = deque(keys)
    for _ in range(limit):
        key = active.popleft()
        yield queues[key].popleft()
        if queues[key]:
            active.append(key)


def screen_aliases(train, fps, quarantine):
    # A mirrored/cropped derivative can have its own hash. If any variant of the
    # underlying source photo matches a holdout, remove every derivative of it.
    origins = defaultdict(list)
    bytesets = defaultdict(list)
    for r in train:
        origins[r.identity].append(r)
        bytesets[fps[r.image].sha].append(r)
    parents = {k:k for k in origins}

    def representative(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    exclude = {}
    for siblings in bytesets.values():
        if len(siblings) < 2:
            continue
        root = representative(siblings[0].identity)
        for r in siblings[1:]:
            parents[representative(r.identity)] = root
        # Preserve a complete annotation if another source provided only its subset.
        # Incompatible geometry/classes for identical pixels require human review.
        geometry = []
        for r in siblings:
            annotations(r)
            boxes = {tuple([int(fields[0])] + [round(float(x),5) for x in fields[1:]])
                     for fields in (line.split() for line in r.label.read_text(encoding="utf-8-sig").splitlines()) if fields}
            geometry.append(boxes)
        largest = max(geometry, key=len)
        if all(s.issubset(largest) for s in geometry):
            for r, boxes in zip(siblings, geometry):
                if boxes != largest:
                    exclude[r] = "partial_label_exact_duplicate"
        else:
            for r in siblings:
                exclude[r] = "conflicting_labels_exact_duplicate"
    aliases = {i:representative(i) for i in origins}
    clusters = defaultdict(list)
    for i, group in origins.items():
        clusters[aliases[i]].extend(group)
    for siblings in clusters.values():
        if len(siblings) > 1 and any(quarantine.match(r, fps[r.image], True) for r in siblings):
            quarantine.identities.update(r.identity for r in siblings)
        if any(exclude.get(r) == "conflicting_labels_exact_duplicate" for r in siblings):
            for r in siblings:
                exclude[r] = "conflicting_labels_exact_duplicate"
    return exclude, aliases


def plan(rows, fps, args):
    quarantine, seen = MatchIndex(), MatchIndex()
    frozen = []
    split_hashes = defaultdict(set)
    split_groups = defaultdict(set)
    for row in rows:
        if row.split == "train":
            continue
        fp = fps[row.image]
        quarantine.add(row, fp)
        if row.source == BASE_SOURCE:
            frozen.append(example(row))
            split_hashes[row.split].add(fp.sha)
            split_groups[row.split].add(row.capture)
    if not split_hashes["val"] or not split_hashes["test"]:
        raise ValueError("The base dataset must have distinct validation and test splits")
    if split_hashes["val"] & split_hashes["test"] or (split_groups["val"] & split_groups["test"]) - {None}:
        raise ValueError("Base validation and test overlap in SHA256 or capture group")
    rejected = defaultdict(Counter)
    base = []
    pools = defaultdict(list)
    num_backgrounds = 0
    train = sorted((r for r in rows if r.split == "train"),
                   key=lambda r: (r.source != BASE_SOURCE, not r.original, priority(r, args.seed)))
    exclude, aliases = screen_aliases(train, fps, quarantine)
    chosen_origins = set()
    for n, row in enumerate(train):
        if n and n % 10000 == 0:
            print(f"Screened {n:,}/{len(train):,} candidate training files", flush=True)
        fp = fps[row.image]
        if row.variant.casefold() in {"missing_upstream_origin","synthetic","ai-generated","ai_generated","generative"}:
            rejected[row.source][row.variant] += 1
            continue
        if row in exclude:
            rejected[row.source][exclude[row]] += 1
            continue
        alias = aliases[row.identity]
        if alias in chosen_origins:
            rejected[row.source]["origin"] += 1
            continue
        ex = example(row)
        is_base = row.source == BASE_SOURCE
        if not ex.mask and (not is_base or num_backgrounds >= args.backgrounds):
            rejected[row.source]["background_sampling"] += 1
            continue
        reason = quarantine.match(row, fp, quarantine=True)
        if reason:
            rejected[row.source]["holdout_" + reason] += 1
            continue
        reason = seen.match(row, fp)
        if reason:
            rejected[row.source][reason] += 1
            chosen_origins.add(alias)
            continue
        seen.add(row, fp)
        chosen_origins.add(alias)
        if is_base:
            base.append(ex)
            num_backgrounds += not ex.mask
        else:
            pools[ex.mask].append(ex)
    limits = select_masks(base, pools, args.target)
    selected = list(base)
    rng = random.Random(args.seed)
    for mask in sorted(limits):
        selected.extend(diverse_prefix(pools[mask], limits[mask], rng))
    output = selected + frozen
    stats = {s: counts([ex for ex in output if ex.row.split == s]) for s in ("train","val","test")}
    source_summary = {}
    source_inputs = defaultdict(Counter)
    source_grouped = defaultdict(lambda: defaultdict(list))
    for r in rows:
        source_inputs[r.source][r.split] += 1
    for ex in output:
        source_grouped[ex.row.source][ex.row.split].append(ex)
    for source in sorted(source_inputs):
        example_row = next(r for r in rows if r.source == source)
        source_summary[source] = {"url":example_row.url, "license":example_row.license,
                                  "input": dict(source_inputs[source]), "screened_out":dict(rejected[source]),
                                  "chosen":{s:counts(es) for s,es in source_grouped[source].items()}}
    eligible = counts(base + list(itertools.chain.from_iterable(pools.values())))["positive_images"]
    return output, {"target":args.target, "seed":args.seed, "base_background_limit":args.backgrounds,
                    "eligible_train_positive_images":eligible, "splits":stats, "sources":source_summary,
                    "quota_met":all(n >= args.target for n in stats["train"]["positive_images"].values()),
                    "holdouts":"All original recycling6 validation/test rows; external validation/test used only for overlap exclusion.",
                    "duplicates":"Source origin/capture groups, SHA-256, and D4 perceptual hash distance <=4 plus mean thumbnail difference <=9. Heuristics cannot guarantee identity for every crop or video burst."}


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def compatible_publication(output, selected, fps):
    lineage = output / "audit/manifest.csv"
    if not (lineage.is_file() and (output / "audit/summary.json").is_file() and (output / "data.yaml").is_file()):
        return False
    configuration = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    if configuration.get("names") != NAMES or configuration.get("nc") != len(NAMES):
        return False
    split_sizes = Counter(e.row.split for e in selected)
    for split in ("train","val","test"):
        for kind in ("images","labels"):
            folder = output / kind / split
            if not folder.is_dir() or sum(1 for _ in folder.iterdir()) != split_sizes[split]:
                return False
    requested = {(e.row.split,e.row.source,e.row.image):e.row for e in selected}
    with lineage.open(encoding="utf-8-sig", newline="") as f:
        for result in csv.DictReader(f):
            row = requested.pop((result["split"], result["source"], Path(result["source_image"])), None)
            if row is None or fps[row.image].sha != result["image_sha256"]:
                return False
            image, label = output / result["image"], output / result["label"]
            if not image.is_file() or not label.is_file():
                return False
            if not os.path.samefile(image,row.image) and hashlib.sha256(image.read_bytes()).hexdigest() != result["image_sha256"]:
                return False
            if row.label.read_bytes() != label.read_bytes():
                return False
    return not requested


def materialize(output, selected, fps, summary, training_dataset=None, publisher_splits=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if compatible_publication(output, selected, fps):
            print(f"Verified previously published image/label pairs in {output}", flush=True)
            return
        raise FileExistsError(f"Dataset output already exists. Choose another --output to preserve it: {output}")
    staging = Path(tempfile.mkdtemp(prefix="." + output.name + "-assembling-", dir=output.parent))
    try:
        audit = staging / "audit"
        audit.mkdir()
        for kind, split in itertools.product(("images","labels"),("train","val","test")):
            (staging / kind / split).mkdir(parents=True)
        fields = ("split","publisher_split","image","label","source","origin","origin_namespace","group","variant","source_url","license","source_image",
                  "source_label","image_sha256","label_sha256","classes")
        integrity = defaultdict(list)
        with (audit / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for ex in selected:
                r = ex.row
                sha = fps[r.image].sha
                stem = r.image.stem if r.source == BASE_SOURCE else "ext_" + sha[:32]
                image = Path("images",r.split,stem + r.image.suffix.lower())
                label = Path("labels",r.split,stem + ".txt")
                link_or_copy(r.image, staging / image)
                label_bytes = r.label.read_bytes()
                (staging / label).write_bytes(label_bytes)
                label_sha = hashlib.sha256(label_bytes).hexdigest()
                integrity[r.split].append(f"{r.split}/{sha}/{label_sha}\n")
                writer.writerow(dict(split=r.split,publisher_split=(publisher_splits or {}).get(r.image,r.split),
                                     image=image.as_posix(),label=label.as_posix(),source=r.source,
                                     origin=r.origin,origin_namespace=r.namespace,group=r.group,variant=r.variant,source_url=r.url,license=r.license,
                                     source_image=str(r.image),source_label=str(r.label),image_sha256=sha,
                                     label_sha256=label_sha,
                                     classes=" ".join(str(i) for i in sorted(set(ex.boxes)))))
        config = {"train":"images/train","val":"images/val","test":"images/test","nc":len(NAMES),"names":NAMES}
        if training_dataset:
            for split in ("train","val"):
                path = training_dataset / "images" / split
                try:
                    config[split] = Path(os.path.relpath(path,output)).as_posix()
                except ValueError:  # Windows volumes cannot express relative paths between drives.
                    config[split] = path.as_posix()
        (staging / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        aggregate = hashlib.sha256()
        for split in ("train","val","test"):
            for line in sorted(integrity[split]):
                aggregate.update(line.encode("ascii"))
        summary["dataset_sha256"] = aggregate.hexdigest()
        (audit / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        for s, stats in summary["splits"].items():
            for kind in ("images", "labels"):
                ct = sum(1 for _ in (staging / kind / s).iterdir())
                if ct != stats["images"]:
                    raise RuntimeError(f"{s} {kind}: expected {stats['images']} found {ct}")
        staging.rename(output)
    except BaseException:
        if staging.parent.resolve() == output.parent.resolve() and staging.name.startswith("." + output.name + "-assembling-"):
            shutil.rmtree(staging)
        raise


def export_external(rows, fps, args):
    published = args.output.resolve()
    main_summary = json.loads((published / "audit/summary.json").read_text(encoding="utf-8"))
    used_sources = {source for source, report in main_summary["sources"].items()
                    if source != BASE_SOURCE and report["chosen"].get("train", {}).get("images", 0)}
    selected_index = MatchIndex()
    by_path = {(r.source, r.image):r for r in rows}
    # The initial checkpoint used the entire base training split, including photos
    # omitted from this balanced fine-tuning run. Quarantine its complete history.
    base_counts = Counter()
    for row in rows:
        if row.source == BASE_SOURCE:
            selected_index.add(row, fps[row.image])
            base_counts[row.split] += 1
    with (published / "audit/manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for old in csv.DictReader(f):
            row = by_path.get((old["source"], Path(old["source_image"])))
            if not row or fps[row.image].sha != old["image_sha256"]:
                raise ValueError(f"Source inputs have changed: {old['source_image']}")
            selected_index.add(row, fps[row.image])
    evaluation_index = MatchIndex()
    selected, origins = [], {}
    totals = Counter()
    reasons = defaultdict(Counter)
    provider_splits = defaultdict(Counter)
    rng = random.Random(args.seed)
    limit = args.external_limit
    for split in ("test", "val"):
        candidates = sorted((r for r in rows if r.split == split and r.source in used_sources),
                            key=lambda r: (not r.original, priority(r, args.seed)))
        queues = defaultdict(deque)
        for row in candidates:
            if row.label is not None and row.label.is_file():
                queues[row.source].append(row)
            else:
                reasons[row.source]["no_reviewed_label"] += 1
        keys = sorted(queues)
        rng.shuffle(keys)
        active = deque(keys)
        while active and any(totals[i] < limit for i in range(len(NAMES))):
            source = active.popleft()
            row = queues[source].popleft()
            if queues[source]:
                active.append(source)
            ex = example(row)
            ids = set(ex.boxes)
            if not any(totals[i] < limit for i in ids):
                reasons[source]["background_or_quota_satisfied"] += 1
                continue
            fp = fps[row.image]
            reason = selected_index.match(row, fp, quarantine=True)
            if reason:
                reasons[source]["overlap_with_main_" + reason] += 1
                continue
            reason = evaluation_index.match(row, fp, quarantine=True)
            if reason:
                reasons[source]["repeat_in_external_test_" + reason] += 1
                continue
            evaluation_index.add(row, fp)
            origins[row.image] = split
            provider_splits[source][split] += 1
            totals.update(ids)
            selected.append(Example(replace(row, split="test"), ex.mask, ex.boxes))
    source_counts = {s:counts([ex for ex in selected if ex.row.source == s]) for s in sorted(provider_splits)}
    summary = {"external_target_positive_images":limit, "splits":{"test":counts(selected)},
               "prior_base_quarantine":dict(base_counts),
               "source_counts":source_counts,
               "eligible_publishers":sorted(used_sources),
               "publisher_splits_chosen":provider_splits,"screened_out":reasons,
               "notes":"Independent secondary evaluation only. Publisher test preferred; validation used for class shortfalls. Positive-image sample does not estimate deployment prevalence."}
    print(json.dumps(summary, indent=2), flush=True)
    if not selected:
        raise SystemExit("No independently held-out remapped labels available. No secondary test was published.")
    materialize(args.external_output.resolve(), selected, fps, summary, published, origins)
    print(f"Published {args.external_output.resolve() / 'data.yaml'}")


def enrich_provenance(summary, manifests):
    allowed_keys = {"project","version","public_project_license","archived_export_license","source_classes",
                    "native_id_names","target_map","mapping","native_to_project","counts","staged","policy",
                    "curation","excluded_train"}
    for manifest in manifests:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            first = next(csv.DictReader(f), None)
        if not first or first["source"] not in summary["sources"]:
            continue
        summary["sources"][first["source"]]["input_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for name in ("provenance.json","source_report.json","source.json"):
            path = manifest.parent / name
            if path.is_file():
                detail = json.loads(path.read_text(encoding="utf-8-sig"))
                summary["sources"][first["source"]]["upstream"] = {k:v for k,v in detail.items() if k in allowed_keys}
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--manifest",type=Path,action="append",help="Repeat for individual approved, remapped source manifests.")
    parser.add_argument("--exclude-source", action="append", default=[], help="Skip this manifest source slug, e.g. edwin.")
    parser.add_argument("--output", type=Path, default=HERE / "rebuilt_dataset",
                        help="New output directory for the images, labels, audit, and data.yaml.")
    parser.add_argument("--cache",type=Path,default=HERE/".cache/image_fps.sqlite")
    parser.add_argument("--summary",type=Path,default=HERE/"last_plan.json")
    parser.add_argument("--target",type=int,default=5000)
    parser.add_argument("--backgrounds",type=int,default=256)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--workers",type=int,default=10)
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--allow-partial",action="store_true")
    parser.add_argument("--prime",action="store_true",help="Warm image fingerprints only.")
    parser.add_argument("--external-eval-only",action="store_true",help="Build an independent secondary test after training data publication.")
    parser.add_argument("--external-output",type=Path,default=HERE/"external_evaluation")
    parser.add_argument("--external-limit",type=int,default=100)
    args=parser.parse_args()
    if min(args.target, args.workers, args.external_limit) < 1 or args.backgrounds < 0:
        parser.error("expected positive target and worker count, nonnegative backgrounds")
    manifests = args.manifest if args.manifest is not None else sorted((PROJECT_ROOT/"six5000_sources").rglob("manifest.csv"))
    manifest_stamps = {p:(p.stat().st_size, p.stat().st_mtime_ns) for p in manifests}
    rows = read_sources(args.base.resolve(), [p.resolve() for p in manifests], set(args.exclude_source))
    print(f"Reading {len(rows):,} source rows from base + {len(manifests)} source manifests", flush=True)
    fps = fingerprints(rows,args.cache,args.workers)
    if args.prime:
        return
    if args.external_eval_only:
        export_external(rows, fps, args)
        return
    selected, summary = plan(rows, fps, args)
    changed = [str(p) for p,stamp in manifest_stamps.items() if stamp != (p.stat().st_size,p.stat().st_mtime_ns)]
    if changed:
        raise SystemExit(f"Inputs updated during screening; retry with the latest curated manifests: {changed}")
    summary["sources_excluded_by_request"] = args.exclude_source
    enrich_provenance(summary, manifests)
    args.summary.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=args.summary.parent,delete=False,encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        temporary = f.name
    os.replace(temporary,args.summary)
    print(json.dumps(summary["splits"]["train"], indent=2), flush=True)
    print(f"Quota met: {summary['quota_met']}. Summary: {args.summary}", flush=True)
    if args.report_only:
        return
    if not summary["quota_met"] and not args.allow_partial:
        raise SystemExit("Some class quotas are short. Dataset was not published.")
    materialize(args.output.resolve(), selected, fps, summary)
    print(f"Published {args.output.resolve() / 'data.yaml'}", flush=True)


if __name__ == "__main__":
    main()
