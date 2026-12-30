"""FloodNet veri seti inceleme aracı (CLI).

Kullanım:
    python -m src.data.inspect_dataset --data-root C:/Datasets/FloodNet
    python -m src.data.inspect_dataset --limit 50      # hızlı deneme

Üretilen çıktılar:
    reports/dataset_stats.json         Tüm ham istatistikler
    reports/class_distribution.csv     Split x sınıf piksel/görüntü sayıları
    reports/file_issues.csv            Eksik/eşleşmeyen/bozuk/boyut uyumsuz dosyalar
    reports/inspection_summary.md      Otomatik özet + yeterlilik değerlendirmesi
    results/figures/samples_<split>.png
    results/figures/class_distribution.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from src.config import FIGURES_DIR, REPORTS_DIR, SPLITS_DIR, get_dataset_root
from src.data.classes import NUM_CANDIDATE_CLASSES, class_name
from src.data.discovery import cross_split_overlap, pair_files, scan_directories
from src.data.mask_stats import aggregate, analyze_pairs
from src.data.visualize import plot_class_distribution, plot_samples

RARE_PIXEL_PCT = 1.0  # %1'in altındaki sınıflar "nadir" kabul edilir


def assess(split_stats: dict, split_pairs: dict) -> list[str]:
    """Gerçek istatistiklere dayanarak eğitim yeterliliği bulgularını üretir."""
    notes = []
    labeled = {s: len(sp.pairs) for s, sp in split_pairs.items()}
    if labeled.get("train", 0) == 0:
        notes.append("KRİTİK: 'train' split'inde etiketli görüntü bulunamadı.")
    for s in ("val", "test"):
        if s in split_pairs and labeled.get(s, 0) == 0:
            notes.append(f"UYARI: '{s}' split'inde etiketli görüntü yok; değerlendirme için train'den ayrılmalı.")
    all_vals = sorted({v for st in split_stats.values() for v in st["observed_values"]})
    unexpected = [v for v in all_vals if v >= NUM_CANDIDATE_CLASSES]
    if unexpected:
        notes.append(f"UYARI: Aday sınıf aralığı (0..{NUM_CANDIDATE_CLASSES - 1}) dışında değerler: {unexpected}.")
    missing = [v for v in range(NUM_CANDIDATE_CLASSES) if v not in all_vals]
    if missing and all_vals:
        notes.append(f"UYARI: Hiç gözlenmeyen aday sınıflar: {[f'{v}:{class_name(v)}' for v in missing]}.")
    for s, st in sorted(split_stats.items()):
        tot = max(1, st["total_pixels"])
        rare = [f"{v}:{class_name(v)} (%{100 * c / tot:.2f})" for v, c in st["pixel_counts"].items()
                if 100 * c / tot < RARE_PIXEL_PCT]
        if rare:
            notes.append(f"Sınıf dengesizliği [{s}]: %{RARE_PIXEL_PCT} altı sınıflar: {', '.join(rare)}.")
        counts = [c for c in st["pixel_counts"].values() if c > 0]
        if len(counts) > 1:
            notes.append(f"[{s}] en sık / en nadir sınıf piksel oranı: {max(counts) / min(counts):.0f}x.")
        if st["size_mismatch"]:
            notes.append(f"UYARI [{s}]: {len(st['size_mismatch'])} çiftte görüntü/maske boyutu farklı.")
        if st["n_errors"]:
            notes.append(f"UYARI [{s}]: {st['n_errors']} dosya okunamadı.")
        if st["n_rgb_masks"]:
            notes.append(f"UYARI [{s}]: {st['n_rgb_masks']} maske renkli (RGB); renk->ID dönüşümü gerekir.")
        if len(st["image_sizes"]) > 1:
            notes.append(f"[{s}] birden fazla görüntü çözünürlüğü var: {st['image_sizes']}.")
    flood_ids = {1: "Building-Flooded", 3: "Road-Flooded"}
    for v, n in flood_ids.items():
        present = sum(st["image_presence"].get(v, 0) for st in split_stats.values())
        notes.append(f"Sel ayrımı: değer {v} (aday '{n}') {present} etiketli görüntüde bulundu."
                     if present else f"UYARI: değer {v} (aday '{n}') hiçbir maskede yok.")
    return notes


def write_csvs(split_stats: dict, split_pairs: dict, reports_dir: Path) -> None:
    with open(reports_dir / "class_distribution.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "value", "candidate_class", "pixels", "pixel_pct", "images_with_class",
                    "image_pct"])
        for s, st in sorted(split_stats.items()):
            tot = max(1, st["total_pixels"])
            n = max(1, st["n_pairs"] - st["n_errors"])
            for v in st["observed_values"]:
                w.writerow([s, v, class_name(v), st["pixel_counts"][v],
                            f"{100 * st['pixel_counts'][v] / tot:.4f}",
                            st["image_presence"][v], f"{100 * st['image_presence'][v] / n:.2f}"])
    with open(reports_dir / "file_issues.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "issue", "path", "detail"])
        for s, sp in sorted(split_pairs.items()):
            for p in sp.images_without_mask:
                w.writerow([s, "image_without_mask", p, ""])
            for p in sp.masks_without_image:
                w.writerow([s, "mask_without_image", p, ""])
            for k in sp.duplicate_keys:
                w.writerow([s, "duplicate_key", k, ""])
        for s, st in sorted(split_stats.items()):
            for e in st["errors"]:
                w.writerow([s, "read_error", e["mask"], e["error"]])
            for m in st["size_mismatch"]:
                w.writerow([s, "size_mismatch", m["mask"], f"img={m['image_size']} mask={m['mask_size']}"])


def write_summary(path: Path, root: Path, dirs, split_pairs, split_stats, overlap, notes, figs) -> None:
    L = [f"# Otomatik Veri Seti İnceleme Özeti", "",
         f"- Tarih: {datetime.now():%Y-%m-%d %H:%M}", f"- Kök klasör: `{root}`", "",
         "## Keşfedilen klasörler", "",
         "| Klasör | Split | Rol | Dosya | Uzantılar | Örnek mod | Çelişki |", "|---|---|---|---|---|---|---|"]
    for d in dirs:
        L.append(f"| `{d.path.relative_to(root)}` | {d.split} | {d.role} | {d.n_files} | "
                 f"{dict(d.exts)} | {d.sample_mode} | {'EVET' if d.conflict else '-'} |")
    L += ["", "## Eşleşme durumu", "",
          "| Split | Eşleşen çift | Maskesiz görüntü | Görüntüsüz maske | Tekrarlı anahtar |",
          "|---|---|---|---|---|"]
    for s, sp in sorted(split_pairs.items()):
        L.append(f"| {s} | {len(sp.pairs)} | {len(sp.images_without_mask)} | "
                 f"{len(sp.masks_without_image)} | {len(sp.duplicate_keys)} |")
    L += ["", f"Split'ler arası ortak dosya adı (sızıntı kontrolü): "
          f"{ {k: len(v) for k, v in overlap.items()} or 'yok'}", "", "## Sınıf dağılımı", ""]
    for s, st in sorted(split_stats.items()):
        tot = max(1, st["total_pixels"])
        n = max(1, st["n_pairs"] - st["n_errors"])
        L += [f"### {s} ({st['n_pairs']} çift, maske modları: {st['mask_modes']}, "
              f"çözünürlükler: {st['image_sizes']})", "",
              "| Değer | Aday sınıf | Piksel % | Görüntü sayısı | Görüntü % |", "|---|---|---|---|---|"]
        for v in st["observed_values"]:
            L.append(f"| {v} | {class_name(v)} | {100 * st['pixel_counts'][v] / tot:.3f} | "
                     f"{st['image_presence'][v]} | {100 * st['image_presence'][v] / n:.1f} |")
        L.append("")
    L += ["## Değerlendirme", ""] + [f"- {n}" for n in notes]
    L += ["", "## Görseller", ""] + [f"- `{p}`" for p in figs]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_per_image_csv(rows, split_stats: dict, root: Path, out: Path) -> None:
    """Her maske için sınıf (piksel değeri) başına piksel sayısı. Sınıf örnekleri ve
    ileride dengeli örnekleme/sınıf ağırlığı hesabı için kullanılır."""
    values = sorted({v for st in split_stats.values() for v in st["observed_values"]})
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "image", "mask", "width", "height"] + [f"v{v}" for v in values])
        for s, r in rows:
            w.writerow([s, Path(r.image).relative_to(root).as_posix(), Path(r.mask).relative_to(root).as_posix(),
                        r.mask_size[0], r.mask_size[1]] + [int(r.counts[v]) for v in values])


def run(root: Path, reports_dir: Path, figures_dir: Path, workers: int = 4, limit: int | None = None,
        n_samples: int = 4, seed: int = 42, verify_images: bool = False, progress: bool = True,
        splits_dir: Path | None = None) -> dict:
    if not root.exists():
        raise FileNotFoundError(f"Veri seti klasörü yok: {root}  (önce src.data.download ile indirin)")
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dirs = scan_directories(root)
    split_pairs = pair_files(dirs)
    overlap = cross_split_overlap(split_pairs)
    rng = random.Random(seed)

    split_stats, figs, per_image_rows = {}, [], []
    for s, sp in sorted(split_pairs.items()):
        pairs = sp.pairs if limit is None else sp.pairs[:limit]
        if not pairs:
            continue
        results = analyze_pairs(pairs, workers, verify_images, progress)
        split_stats[s] = aggregate(results)
        per_image_rows += [(s, r) for r in results if r.counts is not None]
        sample = rng.sample(pairs, min(n_samples, len(pairs)))
        figs.append(plot_samples(sample, figures_dir / f"samples_{s}.png", f"FloodNet örnekleri - {s}"))
    if split_stats:
        figs.append(plot_class_distribution(split_stats, figures_dir / "class_distribution.png"))
    write_per_image_csv(per_image_rows, split_stats, root, reports_dir / "per_image_class_pixels.csv")

    notes = assess(split_stats, split_pairs)
    if limit is not None:
        notes.insert(0, f"NOT: --limit={limit} ile çalıştırıldı; istatistikler veri setinin TAMAMINI yansıtmaz.")
    stats = {
        "root": str(root), "limit": limit,
        "directories": [{"path": str(d.path), "split": d.split, "role": d.role, "n_files": d.n_files,
                         "exts": dict(d.exts), "sample_mode": d.sample_mode, "name_hint": d.name_hint,
                         "conflict": d.conflict} for d in dirs],
        "pairing": {s: {"pairs": len(sp.pairs), "images_without_mask": len(sp.images_without_mask),
                        "masks_without_image": len(sp.masks_without_image),
                        "duplicate_keys": len(sp.duplicate_keys)} for s, sp in split_pairs.items()},
        "cross_split_overlap": {k: len(v) for k, v in overlap.items()},
        "splits": split_stats, "assessment": notes,
    }
    (reports_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    write_csvs(split_stats, split_pairs, reports_dir)
    write_summary(reports_dir / "inspection_summary.md", root, dirs, split_pairs, split_stats, overlap, notes, figs)
    if splits_dir is not None:
        write_pair_lists(split_pairs, root, splits_dir)
    return stats


def write_pair_lists(split_pairs: dict, root: Path, splits_dir: Path) -> None:
    """Resmî split'lerdeki eşleşen çiftleri köke göreli yollarla CSV olarak kaydeder (sonraki aşamalar için)."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for s, sp in split_pairs.items():
        if not sp.pairs:
            continue
        with open(splits_dir / f"{s}_pairs.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "mask"])
            for i, m in sp.pairs:
                w.writerow([i.relative_to(root).as_posix(), m.relative_to(root).as_posix()])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="FloodNet veri seti inceleme aracı")
    p.add_argument("--data-root", default=None)
    p.add_argument("--reports-dir", default=str(REPORTS_DIR))
    p.add_argument("--figures-dir", default=str(FIGURES_DIR))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="Split başına en fazla N çift (hızlı test)")
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-images", action="store_true", help="Görüntüleri tamamen çözerek bozukluk kontrolü")
    a = p.parse_args(argv)
    root = get_dataset_root(a.data_root)
    try:
        stats = run(root, Path(a.reports_dir), Path(a.figures_dir), a.workers, a.limit, a.samples,
                    a.seed, a.verify_images, splits_dir=None if a.limit else SPLITS_DIR)
    except FileNotFoundError as e:
        print(e)
        return 1
    print(json.dumps(stats["pairing"], indent=2))
    print("\n".join(stats["assessment"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
