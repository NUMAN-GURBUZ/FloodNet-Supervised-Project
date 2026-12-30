"""Bilimsel Arayüz Tasarım Sistemi ve UI Bileşenleri — FloodNet.

Bu modül:
- Açık renkli, sade ve tutarlı bilimsel tasarım sistemi CSS değişkenlerini sağlar.
- Hücre bazlı etki skoruna göre en kritik hücreleri sıralar.
- Üst başlık, özet metrik şeridi, risk lejantı, hücre telemetri kartı ve
  sadeleştirilmiş bilgilendirme bileşenlerini üretir.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.analysis.grid import CellData, GridAnalysisResult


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
    """Açık, sade ve bilimsel görüntü analiz arayüzü için CSS tasarım sistemini döndürür."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        /* Yüzeyler */
        --bg-canvas: #F6F7F9;
        --bg-surface: #FFFFFF;
        --bg-subtle: #F1F4F8;
        --bg-sidebar: #FFFFFF;

        /* Kenarlıklar ve Gölgeler */
        --border-default: #DDE3EA;
        --border-strong: #CBD5E1;
        --shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);

        /* Tipografi Renkleri (Lacivert ve Koyu Gri) */
        --text-primary: #0F172A;
        --text-navy: #1E3A5F;
        --text-secondary: #334155;
        --text-muted: #64748B;

        /* Açık Su Göstergesi (Mavi Tonları) */
        --water-fg: #0369A1;
        --water-bg: #F0F9FF;
        --water-border: #BAE6FD;

        /* Risk Seviyeleri (Yalnızca Risk Kategorilerinde Kullanılır) */
        --risk-low-fg: #15803D;
        --risk-low-bg: #F0FDF4;
        --risk-low-border: #BBF7D0;
        --risk-low-dot: #2ECC71;

        --risk-med-fg: #B45309;
        --risk-med-bg: #FFFBEB;
        --risk-med-border: #FDE68A;
        --risk-med-dot: #E67E22;

        --risk-high-fg: #B91C1C;
        --risk-high-bg: #FEF2F2;
        --risk-high-border: #FECACA;
        --risk-high-dot: #E74C3C;

        /* Ölçek ve Köşe Yuvarlatma */
        --radius-sm: 4px;
        --radius-md: 6px;
        --space-xs: 6px;
        --space-sm: 10px;
        --space-md: 16px;
        --space-lg: 20px;

        /* Yazı Tipleri */
        --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Genel Uygulama Tuvali */
    .stApp {
        background-color: var(--bg-canvas);
        font-family: var(--font-sans);
        color: var(--text-primary);
    }

    /* Streamlit Üst Araç Çubuğu */
    header[data-testid="stHeader"] {
        background-color: var(--bg-canvas) !important;
        border-bottom: 1px solid var(--border-default);
        height: 2.8rem;
    }

    /* Ana İçerik Üst/Yan Boşlukları */
    .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.8rem !important;
        padding-bottom: 2.4rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 1440px;
    }

    /* Tipografi Hiyerarşisi */
    h1, h2, h3, h4, h5 {
        font-family: var(--font-sans) !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.015em;
    }

    h3 {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        margin-top: 0.4rem !important;
        margin-bottom: 0.6rem !important;
    }

    h4 {
        font-size: 0.92rem !important;
        font-weight: 600 !important;
        color: var(--text-navy) !important;
        margin-top: 0.3rem !important;
        margin-bottom: 0.45rem !important;
    }

    p, li {
        color: var(--text-secondary);
        line-height: 1.55;
    }

    /* Üst Başlık Çubuğu (Küçük ve Sade) */
    .studio-header {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 12px 18px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 16px;
    }

    .studio-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: var(--text-primary);
        letter-spacing: -0.015em;
        line-height: 1.3;
    }

    .studio-tagline {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-top: 2px;
        line-height: 1.35;
    }

    .status-badge {
        background-color: var(--bg-subtle);
        color: var(--text-navy);
        border: 1px solid var(--border-default);
        padding: 4px 10px;
        border-radius: var(--radius-sm);
        font-size: 0.74rem;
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

    /* Kart Yapıları */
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

    /* Özet Metrik Şeridi */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 12px 0 16px 0;
    }

    .kpi-tile {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 11px 14px;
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
        font-size: 1.25rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.25;
        font-variant-numeric: tabular-nums;
    }

    .kpi-value-navy {
        color: var(--text-navy);
    }

    .kpi-value-high {
        color: var(--risk-high-fg);
    }

    .kpi-value-med {
        color: var(--risk-med-fg);
    }

    .kpi-sub {
        font-size: 0.74rem;
        color: var(--text-muted);
        margin-top: 2px;
    }

    /* Bölüm Başlıkları */
    .section-head {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        border-bottom: 1px solid var(--border-default);
        padding-bottom: 6px;
        margin: 16px 0 12px 0;
    }

    .section-head-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-primary);
    }

    .section-head-meta {
        font-size: 0.78rem;
        color: var(--text-muted);
    }

    /* Görüntü Paneli Başlığı */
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
        font-size: 0.73rem;
        font-weight: 500;
        color: var(--text-muted);
    }

    /* Risk Lejant Şeridi */
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 20px;
        justify-content: center;
        align-items: center;
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
        padding: 9px 16px;
        margin: 8px 0 16px 0;
    }

    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 0.8rem;
        color: var(--text-secondary);
    }

    .legend-swatch {
        width: 11px;
        height: 11px;
        border-radius: 2px;
        display: inline-block;
        flex-shrink: 0;
    }

    /* Telemetri Sayısal Tipografi */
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

    .telemetry-sub {
        font-size: 0.73rem;
        color: var(--text-muted);
        font-family: var(--font-mono);
        margin-top: 2px;
    }

    /* Risk Rozetleri (Kompakt ve Ölçülü) */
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

    /* Bilgilendirme ve Dipnot Şeritleri */
    .info-callout {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-left: 3px solid var(--text-navy);
        border-radius: var(--radius-sm);
        padding: 10px 14px;
        font-size: 0.82rem;
        color: var(--text-secondary);
        margin: 10px 0 14px 0;
        line-height: 1.5;
    }

    .disclaimer-note {
        background-color: var(--bg-subtle);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-sm);
        padding: 10px 14px;
        font-size: 0.77rem;
        color: var(--text-muted);
        margin-top: 18px;
        line-height: 1.5;
    }

    /* Kenar Çubuğu (Sidebar) */
    section[data-testid="stSidebar"] {
        background-color: var(--bg-sidebar);
        border-right: 1px solid var(--border-default);
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
        padding-left: 1.1rem;
        padding-right: 1.1rem;
    }

    .sidebar-section-label {
        font-size: 0.73rem;
        font-weight: 700;
        color: var(--text-navy);
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin: 14px 0 6px 0;
        padding-bottom: 4px;
        border-bottom: 1px solid var(--border-default);
    }

    .sidebar-meta-line {
        font-size: 0.71rem;
        color: var(--text-muted);
        font-family: var(--font-mono);
        margin-top: -4px;
        margin-bottom: 8px;
        white-space: nowrap;
    }

    /* Sekme Çubuğu */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: transparent;
        border-bottom: 1px solid var(--border-default);
        padding: 0;
        margin-bottom: 14px;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0;
        color: var(--text-muted);
        font-weight: 500;
        padding: 8px 14px;
        font-size: 0.88rem;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
        background-color: var(--bg-subtle);
    }

    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        color: var(--text-navy) !important;
        font-weight: 600 !important;
        border-bottom: 2px solid var(--text-navy) !important;
    }

    /* Butonlar */
    .stButton > button,
    .stDownloadButton > button {
        background-color: var(--bg-surface);
        color: var(--text-primary);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-sm);
        box-shadow: var(--shadow-xs);
        font-family: var(--font-sans);
        font-size: 0.82rem;
        font-weight: 500;
        padding: 0.45rem 0.75rem;
        line-height: 1.35;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        border-color: var(--text-navy);
        color: var(--text-navy);
        background-color: var(--bg-subtle);
    }

    .stButton > button[kind="primary"] {
        background-color: var(--text-navy);
        color: #FFFFFF;
        border-color: var(--text-navy);
    }

    .stButton > button[kind="primary"]:hover {
        background-color: #162D4A;
        border-color: #162D4A;
        color: #FFFFFF;
    }

    /* Form Kontrolleri */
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
    [data-testid="stNumberInput"] input {
        background-color: var(--bg-surface) !important;
        border-color: var(--border-default) !important;
        border-radius: var(--radius-sm) !important;
        font-size: 0.84rem !important;
        color: var(--text-primary) !important;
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
        font-size: 1.35rem !important;
        font-weight: 600 !important;
        color: var(--text-primary) !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 0.76rem !important;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        box-shadow: var(--shadow-xs);
    }

    [data-testid="stExpander"] summary {
        font-size: 0.85rem;
        font-weight: 600;
        color: var(--text-navy);
    }

    /* Tablolar ve DataFrame */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        overflow: hidden;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        background-color: var(--bg-surface);
        font-size: 0.84rem;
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

    /* Görüntü Çerçeveleri */
    [data-testid="stImage"] {
        background-color: var(--bg-surface);
        border: 1px solid var(--border-default);
        border-radius: var(--radius-md);
        padding: 8px;
        box-shadow: var(--shadow-xs);
    }

    [data-testid="stImage"] img {
        border-radius: var(--radius-sm);
    }

    [data-testid="stImageCaption"] {
        font-size: 0.76rem !important;
        color: var(--text-muted) !important;
        margin-top: 6px !important;
    }

    @media (max-width: 960px) {
        .kpi-grid,
        .telemetry-grid {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    </style>
    """


def render_app_header(device_label: str) -> str:
    """Sade ve kompakt uygulama üst başlığını üretir."""
    return (
        '<div class="studio-header">'
        '<div>'
        '<div class="studio-title">FloodNet — Sel Görüntüsü Analiz ve Önceliklendirme Sistemi</div>'
        '<div class="studio-tagline">10 Sınıflı Semantik Segmentasyon ve Bölgesel Sel Etki Değerlendirmesi</div>'
        '</div>'
        f'<span class="status-badge"><span class="status-dot"></span>{device_label}</span>'
        '</div>'
    )


def render_summary_metrics_bar(grid_result: GridAnalysisResult) -> str:
    """Aktif görüntü analizi için kompakt 4'lü özet metrik şeridini üretir."""
    scores = [c.impact_score for c in grid_result.cells if c.impact_score is not None]
    mean_score = float(np.mean(scores)) if scores else 0.0
    max_score = float(np.max(scores)) if scores else 0.0
    total_cells = len(grid_result.cells)
    high_cnt = sum(1 for c in grid_result.cells if c.impact_category == "High")
    med_cnt = sum(1 for c in grid_result.cells if c.impact_category == "Medium")
    low_cnt = sum(1 for c in grid_result.cells if c.impact_category == "Low")

    high_cls = "kpi-value kpi-value-high" if high_cnt > 0 else "kpi-value"
    med_cls = "kpi-value kpi-value-med" if med_cnt > 0 else "kpi-value"

    return (
        '<div class="kpi-grid">'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Ortalama Etki Skoru</div>'
        f'<div class="kpi-value kpi-value-navy">{mean_score:.4f}</div>'
        f'<div class="kpi-sub">{grid_result.grid_size[0]}×{grid_result.grid_size[1]} ızgara ({total_cells} hücre)</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Maksimum Hücre Skoru</div>'
        f'<div class="kpi-value kpi-value-navy">{max_score:.4f}</div>'
        '<div class="kpi-sub">En kritik bölge tepe değeri</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Yüksek Riskli Hücre</div>'
        f'<div class="{high_cls}">{high_cnt}</div>'
        f'<div class="kpi-sub">Toplam {total_cells} hücre içinde</div>'
        '</div>'
        '<div class="kpi-tile">'
        '<div class="kpi-label">Orta / Düşük Riskli Hücre</div>'
        f'<div class="{med_cls}">{med_cnt} <span style="font-size:0.85rem; color:#64748B; font-weight:500;">/ {low_cnt}</span></div>'
        '<div class="kpi-sub">Orta / düşük dağılımı</div>'
        '</div>'
        '</div>'
    )


def render_risk_legend(low_threshold: float = 0.15, high_threshold: float = 0.40) -> str:
    """Seçili eşiklere göre sade risk seviyesi lejant şeridini üretir."""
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


def render_section_header(title: str, meta: str = "") -> str:
    """Tutarlı bölüm başlığı ve opsiyonel sağ yardımcı metin üretir."""
    meta_html = f'<span class="section-head-meta">{meta}</span>' if meta else ""
    return f'<div class="section-head"><span class="section-head-title">{title}</span>{meta_html}</div>'


def render_cell_telemetry_card(cell: CellData) -> str:
    """Seçili hücrenin sayısal metriklerini içeren sade telemetri kartını oluşturur."""
    y1, y2, x1, x2 = cell.bounds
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
        '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; padding-bottom:10px; border-bottom:1px solid #DDE3EA;">'
        '<div>'
        f'<span style="font-size:0.95rem; font-weight:600; color:#0F172A;">Hücre [{cell.row}, {cell.col}]</span>'
        f'<span style="font-size:0.78rem; color:#64748B; margin-left:10px; font-family:\'JetBrains Mono\', monospace;">Y [{y1}:{y2}] · X [{x1}:{x2}] · {cell.pixel_count:,} px</span>'
        '</div>'
        f'<span class="{badge_class}">{cat_label}</span>'
        '</div>'
        '<div class="telemetry-grid">'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Sel Etki Skoru</div>'
        f'<div class="telemetry-num" style="font-size:1.2rem; color:#1E3A5F;">{score_val}</div>'
        '<div class="telemetry-sub">Ağırlıklı bileşik skor</div>'
        '</div>'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Su Basmış Bina</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0F172A;">%{cell.building_flooded_fraction*100:.2f}</div>'
        f'<div class="telemetry-sub">{cell.building_flooded_count:,} / {cell.pixel_count:,} px</div>'
        '</div>'
        '<div class="telemetry-cell">'
        '<div class="telemetry-label">Su Basmış Yol</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0F172A;">%{cell.road_flooded_fraction*100:.2f}</div>'
        f'<div class="telemetry-sub">{cell.road_flooded_count:,} / {cell.pixel_count:,} px</div>'
        '</div>'
        '<div class="telemetry-cell telemetry-cell-water">'
        '<div class="telemetry-label" style="color:#0369A1;">Açık Su Kütlesi</div>'
        f'<div class="telemetry-num" style="font-size:1.15rem; color:#0369A1;">%{cell.water_fraction*100:.2f}</div>'
        f'<div class="telemetry-sub" style="color:#0369A1;">{cell.water_count:,} / {cell.pixel_count:,} px</div>'
        '</div>'
        '</div>'
        '</div>'
    )


def render_disclaimer_footer() -> str:
    """Sayfa altındaki sade bilimsel ve operasyonel sorumluluk notunu üretir."""
    return (
        '<div class="disclaimer-note">'
        '<b>Metodolojik Not:</b> Hesaplanan Sel Etki Skoru hava fotoğraflarındaki su kaplama oranlarına dayalı göreli bir önceliklendirme göstergesidir. '
        'Izgara hücreleri gerçek coğrafi koordinatları temsil etmez; yapısal çökme riskini, su derinliğini veya yol güvenliğini garanti etmez.'
        '</div>'
    )
