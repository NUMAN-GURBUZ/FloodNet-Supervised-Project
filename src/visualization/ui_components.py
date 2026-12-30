"""Bilimsel Arayüz Tasarım Sistemi ve UI Bileşenleri — FloodNet.

Bu modül:
- Tamamen açık, sade ve tutarlı bilimsel tasarım sistemi CSS değişkenlerini sağlar.
- Hücre bazlı etki skoruna göre en kritik hücreleri sıralar.
- Üst başlık, 3'lü özet metrik şeridi, dinamik lejantlar, sadeleştirilmiş
  hücre detay kartı ve tek satırlık metodolojik dipnot üretir.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.data.classes import VIS_PALETTE

if TYPE_CHECKING:
    from src.analysis.grid import CellData, GridAnalysisResult

CLASS_LABELS_TR: dict[int, str] = {
    0: "Arka Plan",
    1: "Su Basmış Bina",
    2: "Kuru Bina",
    3: "Su Basmış Yol",
    4: "Kuru Yol",
    5: "Açık Su",
    6: "Ağaç",
    7: "Araç",
    8: "Havuz",
    9: "Çim / Toprak",
}


def get_top_critical_cells(grid_result: GridAnalysisResult, top_k: int = 5) -> list[CellData]:
    """En yüksek etki skoruna sahip ilk K hücreyi skora göre azalan sıralar.

    Args:
        grid_result: Skorlanmış GridAnalysisResult nesnesi.
        top_k: Döndürülecek maksimum hücre sayısı (varsayılan: 5).

    Returns:
        Skora göre sıralanmış CellData listesi.
    """
    valid_cells = [c for c in grid_result.cells if c.impact_score is not None and c.impact_score > 0.0]
    sorted_cells = sorted(valid_cells, key=lambda c: c.impact_score or 0.0, reverse=True)
    return sorted_cells[:top_k]


def get_studio_css() -> str:
    """Tamamen açık, sade ve bilimsel görüntü analiz arayüzü için CSS kurallarını döndürür."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        /* Tamamen Açık Yüzeyler */
        --bg-canvas: #F6F7F9;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F1F4F8;

        /* İnce Kenarlıklar ve Çok Hafif Gölge */
        --border-default: #DDE3EA;
        --border-strong: #CBD5E1;
        --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.035);

        /* Lacivert ve Koyu Gri Tipografi */
        --text-primary: #0F172A;
        --text-navy: #1E3A5F;
        --text-secondary: #334155;
        --text-muted: #64748B;

        /* Açık Su Göstergesi (Mavi Tonları) */
        --water-fg: #0369A1;
        --water-bg: #F0F9FF;
        --water-border: #BAE6FD;

        /* Risk Seviyeleri (Yalnızca Risk Göstergeleri) */
        --risk-low-fg: #15803D;
        --risk-low-bg: #F0FDF4;
        --risk-low-border: #BBF7D0;

        --risk-med-fg: #B45309;
        --risk-med-bg: #FFFBEB;
        --risk-med-border: #FDE68A;

        --risk-high-fg: #B91C1C;
        --risk-high-bg: #FEF2F2;
        --risk-high-border: #FECACA;

        --radius-sm: 4px;
        --radius-md: 6px;
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    html, body, .stApp, [data-testid="stAppViewContainer"], section.stMain {
        background-color: var(--bg-canvas) !important;
        font-family: var(--font-sans);
        color: var(--text-primary);
    }

    /* Streamlit Üst Araç Çubuğu */
    header[data-testid="stHeader"] {
        background-color: var(--bg-canvas) !important;
        border-bottom: 1px solid var(--border-default);
        height: 2.75rem;
    }

    /* Ana İçerik Alanı */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.6rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 2.2rem !important;
        padding-right: 2.2rem !important;
        max-width: 1320px;
    }

    /* Kenar çubuğu açık tutulduğunda da tamamen açık tema */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-surface) !important;
        border-right: 1px solid var(--border-default);
    }

    /* Tipografi */
    h1, h2, h3, h4, h5 {
        font-family: var(--font-sans) !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.015em;
    }

    h4 {
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: var(--text-navy) !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.4rem !important;
    }

    p, li {
        color: var(--text-secondary);
        line-height: 1.55;
    }

    /* Sade Üst Başlık */
    .studio-header {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 12px 18px;
        margin-bottom: 14px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
    }

    .studio-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.02em;
        line-height: 1.25;
    }

    .studio-tagline {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-top: 2px;
    }

    .status-badge {
        background-color: var(--bg-subtle);
        color: var(--text-navy);
        border: 1px solid var(--border-default);
        padding: 4px 10px;
        border-radius: var(--radius-sm);
        font-size: 0.73rem;
        font-weight: 600;
        font-family: var(--font-mono);
        white-space: nowrap;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: var(--text-navy);
        display: inline-block;
    }

    /* Kartlar */
    .studio-card {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 16px 18px;
        margin-bottom: 14px;
    }

    .studio-card-active {
        border-left: 3px solid var(--text-navy);
    }

    /* 3 Temel Analiz Özeti Göstergesi */
    .kpi-grid-3 {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 12px 0 16px 0;
    }

    .kpi-tile {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 12px 16px;
    }

    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }

    .kpi-value {
        font-family: var(--font-mono);
        font-size: 1.3rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.25;
        font-variant-numeric: tabular-nums;
    }

    .kpi-value-navy { color: var(--text-navy); }
    .kpi-value-high { color: var(--risk-high-fg); }
    .kpi-value-med { color: var(--risk-med-fg); }
    .kpi-value-low { color: var(--risk-low-fg); }

    .kpi-sub {
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-top: 2px;
    }

    /* Sade Bölüm Başlığı */
    .section-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid var(--border-default);
        padding-bottom: 6px;
        margin: 18px 0 12px 0;
    }

    .section-head-title {
        font-size: 0.94rem;
        font-weight: 600;
        color: var(--text-primary);
    }

    .section-head-meta {
        font-size: 0.77rem;
        color: var(--text-muted);
    }

    /* Görüntü Başlığı (Temiz, Tek Satır) */
    .canvas-title {
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--text-navy);
        margin-bottom: 6px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }

    .canvas-meta {
        font-family: var(--font-mono);
        font-size: 0.72rem;
        font-weight: 500;
        color: var(--text-muted);
    }

    /* Lejant Şeridi */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 18px;
        justify-content: center;
        align-items: center;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 8px 14px;
        margin: 10px 0 16px 0;
    }

    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.78rem;
        color: var(--text-secondary);
    }

    .legend-swatch {
        width: 11px;
        height: 11px;
        border-radius: 2px;
        display: inline-block;
        flex-shrink: 0;
        border: 1px solid rgba(15, 23, 42, 0.12);
    }

    /* Hücre Detay Kartı (Sadeleştirilmiş) */
    .telemetry-num {
        font-family: var(--font-mono);
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }

    .telemetry-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
    }

    .telemetry-cell {
        background-color: var(--bg-subtle);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-sm);
        padding: 10px 12px;
    }

    .telemetry-cell-water {
        background-color: var(--water-bg);
        border-color: var(--water-border);
    }

    .telemetry-label {
        font-size: 0.71rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 4px;
    }

    /* Risk Rozetleri (Kompakt) */
    .badge-low {
        background-color: var(--risk-low-bg);
        color: var(--risk-low-fg);
        border: 1px solid var(--risk-low-border);
        padding: 3px 9px;
        border-radius: var(--radius-sm);
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .badge-med {
        background-color: var(--risk-med-bg);
        color: var(--risk-med-fg);
        border: 1px solid var(--risk-med-border);
        padding: 3px 9px;
        border-radius: var(--radius-sm);
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }

    .badge-high {
        background-color: var(--risk-high-bg);
        color: var(--risk-high-fg);
        border: 1px solid var(--risk-high-border);
        padding: 3px 9px;
        border-radius: var(--radius-sm);
        font-size: 0.74rem;
        font-weight: 600;
        white-space: nowrap;
    }

    /* Bilgi ve Alt Dipnot */
    .info-callout {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-left: 3px solid var(--text-navy);
        border-radius: var(--radius-sm);
        padding: 9px 14px;
        font-size: 0.81rem;
        color: var(--text-secondary);
        margin: 8px 0 14px 0;
        line-height: 1.45;
    }

    .disclaimer-note {
        font-size: 0.75rem;
        color: var(--text-muted);
        border-top: 1px solid var(--border-default);
        padding-top: 10px;
        margin-top: 20px;
        line-height: 1.45;
    }

    /* Sekme Çubuğu */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: transparent;
        border-bottom: 1px solid var(--border-default);
        padding: 0;
        margin-bottom: 14px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent !important;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        color: var(--text-muted) !important;
        font-weight: 500;
        padding: 8px 14px;
        font-size: 0.88rem;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary) !important;
        background-color: var(--bg-subtle) !important;
    }

    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        color: var(--text-navy) !important;
        font-weight: 600 !important;
        border-bottom: 2px solid var(--text-navy) !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Butonlar */
    .stButton > button,
    .stDownloadButton > button {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-default) !important;
        border-radius: var(--radius-sm) !important;
        box-shadow: var(--shadow-xs);
        font-family: var(--font-sans);
        font-size: 0.82rem;
        font-weight: 500;
        padding: 0.45rem 0.75rem;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: var(--text-navy) !important;
        color: var(--text-navy) !important;
        background-color: var(--bg-subtle) !important;
    }

    .stButton > button[kind="primary"] {
        background-color: var(--text-navy) !important;
        color: #FFFFFF !important;
        border-color: var(--text-navy) !important;
    }

    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stButton > button[kind="primary"] div {
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #162D4A !important;
        border-color: #162D4A !important;
        color: #FFFFFF !important;
    }

    .stButton > button[kind="primary"]:hover p,
    .stButton > button[kind="primary"]:hover span {
        color: #FFFFFF !important;
    }

    /* Yerel Form Kontrolleri (Tam Açık Tema Uyumluluğu) */
    [data-testid="stSelectbox"] label,
    [data-testid="stRadio"] label,
    [data-testid="stSlider"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stCheckbox"] label,
    [data-testid="stFileUploader"] label {
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        color: var(--text-secondary) !important;
    }

    [data-baseweb="select"] > div,
    [data-testid="stNumberInput"] input,
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--bg-surface) !important;
        border-color: var(--border-default) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"] {
        background-color: var(--bg-surface) !important;
        color: var(--text-primary) !important;
        border: 1px solid var(--border-default) !important;
    }

    /* Streamlit Metric Kartları */
    [data-testid="stMetric"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 12px 14px;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.76rem !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
    }

    [data-testid="stMetricValue"] {
        font-family: var(--font-mono) !important;
        font-size: 1.32rem !important;
        font-weight: 600 !important;
        color: var(--text-primary) !important;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background-color: var(--bg-surface) !important;
        border: 1px solid var(--border-default) !important;
        border-radius: var(--radius-md) !important;
        box-shadow: var(--shadow-xs);
    }

    [data-testid="stExpander"] summary {
        font-size: 0.84rem;
        font-weight: 600;
        color: var(--text-navy) !important;
    }

    /* Tablolar */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        overflow: hidden;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        background-color: var(--bg-surface);
        font-size: 0.83rem;
    }

    thead tr th {
        background-color: var(--bg-subtle) !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        border-bottom: 1px solid var(--border-strong) !important;
        padding: 8px 10px !important;
    }

    tbody tr td {
        border-bottom: 1px solid var(--border-default) !important;
        color: var(--text-secondary) !important;
        padding: 7px 10px !important;
    }

    /* Görüntü Alanı (Gereksiz Kalın Çerçeve Yok) */
    [data-testid="stImage"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        padding: 6px;
        box-shadow: var(--shadow-xs);
    }

    [data-testid="stImage"] img {
        border-radius: var(--radius-sm);
    }

    @media (max-width: 960px) {
        .kpi-grid-3,
        .telemetry-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    </style>
    """


def render_app_header(device_label: str) -> str:
    """Yalnızca başlık, kısa açıklama ve donanım durumunu içeren sade üst şerit."""
    return (
        '<div class="studio-header">'
        '<div>'
        '<div class="studio-title">FloodNet</div>'
        '<div class="studio-tagline">Hava görüntülerinden sel etkisinin analizi ve bölgesel önceliklendirme</div>'
        '</div>'
        f'<span class="status-badge"><span class="status-dot"></span>{device_label}</span>'
        '</div>'
    )


def render_summary_metrics_bar(grid_result: GridAnalysisResult) -> str:
    """Ana ekran için 3 temel göstergeyi içeren kompakt özet şeridi."""
    scores = [c.impact_score for c in grid_result.cells if c.impact_score is not None]
    mean_score = float(np.mean(scores)) if scores else 0.0
    total_cells = len(grid_result.cells)
    high_cnt = sum(1 for c in grid_result.cells if c.impact_category == "High")
    med_cnt = sum(1 for c in grid_result.cells if c.impact_category == "Medium")
    low_cnt = sum(1 for c in grid_result.cells if c.impact_category == "Low")

    high_cls = "kpi-value kpi-value-high" if high_cnt > 0 else "kpi-value"

    return (
        '<div class="kpi-grid-3">'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Ortalama Sel Etki Skoru</div>'
        f'<div class="kpi-value kpi-value-navy">{mean_score:.4f}</div>'
        f'<div class="kpi-sub">{grid_result.grid_size[0]}×{grid_result.grid_size[1]} ızgara ({total_cells} hücre)</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Yüksek Riskli Hücre Sayısı</div>'
        f'<div class="{high_cls}">{high_cnt}</div>'
        f'<div class="kpi-sub">Toplam {total_cells} hücre içinde</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Orta ve Düşük Riskli Hücre Dağılımı</div>'
        f'<div class="kpi-value"><span class="kpi-value-med">{med_cnt}</span>'
        f' <span style="font-size:0.86rem; color:#64748B; font-weight:500;">Orta</span> · '
        f'<span class="kpi-value-low">{low_cnt}</span>'
        f' <span style="font-size:0.86rem; color:#64748B; font-weight:500;">Düşük</span></div>'
        '<div class="kpi-sub">Hücre risk dağılımı</div>'
        '</div>'
        '</div>'
    )


def render_risk_legend(low_threshold: float = 0.15, high_threshold: float = 0.40) -> str:
    """Seçili eşiklere göre dinamik 3'lü risk lejant şeridini üretir."""
    return (
        '<div class="legend-bar">'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:#2ECC71;"></span>'
        f'<span><b>Düşük Risk</b> (&lt; {low_threshold:.2f})</span>'
        '</div>'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:#E67E22;"></span>'
        f'<span><b>Orta Risk</b> ({low_threshold:.2f}–{high_threshold:.2f})</span>'
        '</div>'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:#E74C3C;"></span>'
        f'<span><b>Yüksek Risk</b> (&ge; {high_threshold:.2f})</span>'
        '</div>'
        '</div>'
    )


def render_segmentation_legend() -> str:
    """10 sınıflı semantik segmentasyon görünümü için resmi renk paleti lejantını üretir."""
    items = []
    for cls_id in range(10):
        r, g, b = VIS_PALETTE[cls_id]
        label = CLASS_LABELS_TR.get(cls_id, str(cls_id))
        items.append(
            '<div class="legend-item">'
            f'<span class="legend-swatch" style="background-color:rgb({r},{g},{b});"></span>'
            f'<span>{label}</span>'
            '</div>'
        )
    return '<div class="legend-bar">' + "".join(items) + '</div>'


def render_delta_legend() -> str:
    """Model fark haritası (|Delta Score|) görünümü için renk skalası lejantını üretir."""
    return (
        '<div class="legend-bar">'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:rgb(0,0,255);"></span>'
        '<span><b>Düşük Fark</b> (Modeller uyumlu)</span>'
        '</div>'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:rgb(180,200,70);"></span>'
        '<span><b>Orta Fark</b></span>'
        '</div>'
        '<div class="legend-item">'
        '<span class="legend-swatch" style="background-color:rgb(255,0,0);"></span>'
        '<span><b>Yüksek Fark</b> (Model ayrışması)</span>'
        '</div>'
        '</div>'
    )


def render_section_header(title: str, meta: str = "") -> str:
    """Tutarlı bölüm başlığı üretir."""
    meta_html = f'<span class="section-head-meta">{meta}</span>' if meta else ""
    return f'<div class="section-head"><span class="section-head-title">{title}</span>{meta_html}</div>'


def render_cell_telemetry_card(cell: CellData) -> str:
    """Seçili hücrenin yalnızca 5 temel göstergesini (hücre no, skor, 3 oran) gösterir."""
    cat = cell.impact_category or "Low"
    badge_class = {
        "High": "badge-high",
        "Medium": "badge-med",
        "Low": "badge-low",
    }.get(cat, "badge-low")

    cat_label = {
        "High": "Yüksek Risk",
        "Medium": "Orta Risk",
        "Low": "Düşük Risk",
    }.get(cat, "Düşük Risk")

    score_val = f"{cell.impact_score:.4f}" if cell.impact_score is not None else "0.0000"

    return (
        '<div class="studio-card studio-card-active">'
        '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; padding-bottom:8px; border-bottom:1px solid #DDE3EA;">'
        f'<span style="font-size:0.95rem; font-weight:600; color:#0F172A;">Hücre [{cell.row}, {cell.col}]</span>'
        f'<span class="{badge_class}">{cat_label}</span>'
        '</div>'
        '<div class="telemetry-grid">'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Sel Etki Skoru</div>'
        f'<div class="telemetry-num" style="font-size:1.2rem; color:#1E3A5F;">{score_val}</div>'
        '</div>'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Su Basmış Bina</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0F172A;">%{cell.building_flooded_fraction*100:.2f}</div>'
        '</div>'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Su Basmış Yol</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0F172A;">%{cell.road_flooded_fraction*100:.2f}</div>'
        '</div>'
        '<div class="telemetry-cell telemetry-cell-water">'
        '<div class="telemetry-label" style="color:#0369A1;">Açık Su Oranı</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0369A1;">%{cell.water_fraction*100:.2f}</div>'
        '</div>'
        '</div>'
        '</div>'
    )


def render_disclaimer_footer() -> str:
    """Sayfa altındaki tek satırlık sade metodolojik notu üretir."""
    return (
        '<div class="disclaimer-note">'
        'Metodolojik Not: Sel Etki Skoru hava görüntülerindeki semantik su kaplama oranlarına dayalı göreli bir önceliklendirme göstergesidir; '
        'gerçek coğrafi koordinat, su derinliği veya yapısal hasar garantisi vermez.'
        '</div>'
    )
