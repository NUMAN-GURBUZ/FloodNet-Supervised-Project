"""Veri seti klasör yapısını VARSAYIM YAPMADAN keşfeden modül.

Ne yapar:
* Kök klasörü gezer, görüntü içeren tüm klasörleri bulur.
* Her klasörün rolünü (görüntü / maske) hem klasör adından hem de örnek bir
  dosyanın piksel modundan (RGB, L, P...) çıkarır; çelişki varsa raporlar.
* Klasör yolundan split (train/val/test) bilgisini çıkarır.
* Aynı split içindeki görüntü ve maskeleri dosya adı kökünden eşleştirir
  (ör. ``6467.jpg`` <-> ``6467_lab.png``) ve eşleşmeyenleri listeler.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MASK_NAME_TOKENS = {"label", "labels", "mask", "masks", "lab", "gt", "annotation", "annotations"}
MASK_STEM_SUFFIXES = ("_lab", "_label", "_mask", "-label", "-mask", "_gt")
SPLIT_TOKENS = {"train": "train", "training": "train", "val": "val",
                "valid": "val", "validation": "val", "test": "test", "testing": "test"}
MASK_MODES = {"L", "P", "I", "I;16", "1"}


@dataclass
class DirInfo:
    path: Path
    n_files: int
    exts: Counter
    split: str
    role: str                 # "image" | "mask" | "unknown"
    name_hint: str | None     # klasör adından çıkan rol
    sample_mode: str | None   # örnek dosyanın PIL modu
    conflict: bool = False    # ad ve piksel modu çelişiyorsa True


@dataclass
class SplitPairs:
    split: str
    pairs: list[tuple[Path, Path]] = field(default_factory=list)
    images_without_mask: list[Path] = field(default_factory=list)
    masks_without_image: list[Path] = field(default_factory=list)
    duplicate_keys: list[str] = field(default_factory=list)


def _tokens(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]


def detect_split(path: Path, root: Path) -> str:
    """Yol parçalarında (en içten dışa) train/val/test anahtar kelimesi arar."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        parts = path.parts
    for part in reversed(parts):
        for tok in _tokens(part):
            if tok in SPLIT_TOKENS:
                return SPLIT_TOKENS[tok]
    return "unknown"


def _name_hint(dirname: str) -> str | None:
    toks = set(_tokens(dirname))
    if toks & MASK_NAME_TOKENS:
        return "mask"
    if toks & {"img", "image", "images", "org", "rgb"}:
        return "image"
    return None


def _sample_mode(files: list[Path]) -> str | None:
    for f in files[:3]:
        try:
            with Image.open(f) as im:
                return im.mode
        except Exception:  # bozuk dosya keşfi engellemesin
            continue
    return None


def _role(hint: str | None, mode: str | None, exts: Counter) -> tuple[str, bool]:
    mode_role = None
    if mode in MASK_MODES:
        mode_role = "mask"
    elif mode == "RGB" and (exts.get(".jpg", 0) + exts.get(".jpeg", 0)) > 0:
        mode_role = "image"
    if hint and mode_role and hint != mode_role:
        return hint, True
    return hint or mode_role or "unknown", False


def scan_directories(root: Path) -> list[DirInfo]:
    """Kökteki görüntü içeren tüm klasörleri bulur ve sınıflandırır."""
    root = Path(root)
    by_dir: dict[Path, list[Path]] = defaultdict(list)
    for f in root.rglob("*"):
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
            by_dir[f.parent].append(f)
    infos = []
    for d, files in sorted(by_dir.items()):
        files.sort()
        exts = Counter(f.suffix.lower() for f in files)
        hint = _name_hint(d.name)
        mode = _sample_mode(files)
        role, conflict = _role(hint, mode, exts)
        infos.append(DirInfo(d, len(files), exts, detect_split(d, root), role, hint, mode, conflict))
    return infos


def normalize_stem(stem: str) -> str:
    """Maske dosya adındaki bilinen ekleri atarak eşleştirme anahtarını üretir."""
    low = stem.lower()
    for suf in MASK_STEM_SUFFIXES:
        if low.endswith(suf):
            return stem[: -len(suf)]
    return stem


def _list_images(d: Path) -> list[Path]:
    return sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTS)


def pair_files(dir_infos: list[DirInfo]) -> dict[str, SplitPairs]:
    """Her split için görüntü-maske eşleştirmesi yapar."""
    images: dict[str, dict[str, Path]] = defaultdict(dict)
    masks: dict[str, dict[str, Path]] = defaultdict(dict)
    dups: dict[str, list[str]] = defaultdict(list)
    for info in dir_infos:
        if info.role not in ("image", "mask"):
            continue
        target = images if info.role == "image" else masks
        for f in _list_images(info.path):
            key = normalize_stem(f.stem)
            if key in target[info.split]:
                dups[info.split].append(f"{info.role}:{key}")
            target[info.split][key] = f

    result = {}
    for split in sorted(set(images) | set(masks)):
        sp = SplitPairs(split, duplicate_keys=dups.get(split, []))
        imgs, msks = images.get(split, {}), masks.get(split, {})
        for k in sorted(imgs):
            if k in msks:
                sp.pairs.append((imgs[k], msks[k]))
            else:
                sp.images_without_mask.append(imgs[k])
        sp.masks_without_image = [msks[k] for k in sorted(set(msks) - set(imgs))]
        result[split] = sp
    return result


def cross_split_overlap(split_pairs: dict[str, SplitPairs]) -> dict[str, list[str]]:
    """Aynı dosya kökünün birden fazla split'te bulunup bulunmadığını kontrol eder (veri sızıntısı)."""
    keys = {}
    for s, sp in split_pairs.items():
        keys[s] = {normalize_stem(i.stem) for i, _ in sp.pairs} | {i.stem for i in sp.images_without_mask}
    out = {}
    names = sorted(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sorted(keys[a] & keys[b])
            if common:
                out[f"{a}&{b}"] = common
    return out
