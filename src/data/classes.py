"""FloodNet sınıf tanımları.

KAYNAK: Resmî README (https://github.com/BinaLab/FloodNet-Supervised_v1.0)
sınıfları şu sırayla listeler:
  1) Background, 2) Building Flooded, 3) Building Non-Flooded, 4) Road Flooded,
  5) Road Non-Flooded, 6) Water, 7) Tree, 8) Vehicle, 9) Pool, 10) Grass

README piksel değerlerini (ID) AÇIKÇA belirtmez. Aşağıdaki 0..9 eşlemesi bu
sıralamadan türetilmiş bir ADAYDIR. ``inspect_dataset`` aracı gerçek maskelerde
hangi piksel değerlerinin bulunduğunu raporlar; örnek görselleştirmeler
üzerinden eşleme görsel olarak doğrulanmadan bu tablo "kesin" kabul edilmemelidir.
"""
from __future__ import annotations

README_CLASS_ORDER: tuple[str, ...] = (
    "Background",
    "Building-Flooded",
    "Building-Non-Flooded",
    "Road-Flooded",
    "Road-Non-Flooded",
    "Water",
    "Tree",
    "Vehicle",
    "Pool",
    "Grass",
)

# Aday eşleme (DOĞRULANACAK): README sırası -> 0 tabanlı piksel değeri
CANDIDATE_ID_TO_NAME: dict[int, str] = dict(enumerate(README_CLASS_ORDER))
NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(README_CLASS_ORDER)}
NUM_CANDIDATE_CLASSES = len(README_CLASS_ORDER)

# Kolay ve güvenli erişim için adlandırılmış sınıf ID sabitleri
CLASS_BACKGROUND: int = NAME_TO_ID["Background"]
CLASS_BUILDING_FLOODED: int = NAME_TO_ID["Building-Flooded"]
CLASS_BUILDING_NON_FLOODED: int = NAME_TO_ID["Building-Non-Flooded"]
CLASS_ROAD_FLOODED: int = NAME_TO_ID["Road-Flooded"]
CLASS_ROAD_NON_FLOODED: int = NAME_TO_ID["Road-Non-Flooded"]
CLASS_WATER: int = NAME_TO_ID["Water"]
CLASS_TREE: int = NAME_TO_ID["Tree"]
CLASS_VEHICLE: int = NAME_TO_ID["Vehicle"]
CLASS_POOL: int = NAME_TO_ID["Pool"]
CLASS_GRASS: int = NAME_TO_ID["Grass"]

# Yalnızca görselleştirme amaçlı renk paleti (veri setinin resmi paleti DEĞİLDİR).
VIS_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (0, 0, 0),          # Background
    1: (255, 0, 0),        # Building-Flooded
    2: (180, 120, 120),    # Building-Non-Flooded
    3: (160, 150, 20),     # Road-Flooded
    4: (140, 140, 140),    # Road-Non-Flooded
    5: (61, 230, 250),     # Water
    6: (0, 82, 255),       # Tree
    7: (255, 0, 245),      # Vehicle
    8: (255, 235, 0),      # Pool
    9: (4, 250, 7),        # Grass
}
UNKNOWN_COLOR = (255, 255, 255)  # Palette dışında kalan beklenmeyen değerler


def class_name(class_id: int) -> str:
    """ID için aday sınıf adını döndürür; bilinmeyen ID'ler açıkça işaretlenir."""
    return CANDIDATE_ID_TO_NAME.get(class_id, f"UNKNOWN_{class_id}")
