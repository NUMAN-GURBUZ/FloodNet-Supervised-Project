"""Kurumsal ve Bilimsel UI Bileşenleri — FloodNet Analiz Sistemi.

Bu modül:
- Hücre bazlı etki skoruna göre en kritik hücreleri sıralar.
- Kurumsal, temiz ve okunabilir mühendislik arayüzü stillerini (CSS) sağlar.
- Seçili hücrenin kapsamlı metriklerini ve açıklamalarını içeren telemetri kartını üretir.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.analysis.grid import GridAnalysisResult, GridCell


def get_top_critical_cells(grid_result: GridAnalysisResult, top_k: int = 5) -> list[GridCell]:
    """En yüksek etki skoruna sahip ilk K hücreyi skora göre azalan sıralar.

    Args:
        grid_result: Skorlanmış GridAnalysisResult nesnesi.
        top_k: Döndürülecek maksimum hücre sayısı (varsayılan: 5).

    Returns:
        Skora göre sıralanmış GridCell listesi.
    """
    valid_cells = [c for c in grid_result.cells if c.impact_score is not None and c.impact_score > 0.0]
    sorted_cells = sorted(valid_cells, key=lambda c: c.impact_score or 0.0, reverse=True)
    return sorted_cells[:top_k]


def get_studio_css() -> str:
    """Kurumsal, sade ve bilimsel karar destek arayüzü için CSS kurallarını döndürür."""
    return """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    /* Ana Çalışma Alanı */
    .stApp {
        background-color: #0F172A;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        color: #F1F5F9;
    }

    /* Üst Kurumsal Başlık Paneli */
    .studio-header {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .studio-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
        margin-bottom: 4px;
    }
    .studio-tagline {
        font-size: 0.88rem;
        color: #94A3B8;
        line-height: 1.4;
    }
    .status-badge {
        background-color: #0F291E;
        color: #34D399;
        border: 1px solid #059669;
        padding: 6px 12px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.02em;
    }

    /* Kart Yapıları */
    .studio-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }
    .studio-card-active {
        border-left: 4px solid #38BDF8;
    }

    /* Telemetri Yazı Tipi */
    .telemetry-num {
        font-family: 'JetBrains Mono', monospace;
        font-weight: 600;
    }

    /* Risk Rozetleri (Sakin ve Net) */
    .badge-low {
        background-color: #064E3B;
        color: #6EE7B7;
        border: 1px solid #059669;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-med {
        background-color: #78350F;
        color: #FCD34D;
        border: 1px solid #D97706;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-high {
        background-color: #7F1D1D;
        color: #FCA5A5;
        border: 1px solid #DC2626;
        padding: 4px 10px;
        border-radius: 4px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    /* Açıklama ve Bilgilendirme Kutuları */
    .info-callout {
        background-color: #0F2238;
        border-left: 4px solid #0284C7;
        border-radius: 4px;
        padding: 14px 18px;
        font-size: 0.88rem;
        color: #BAE6FD;
        margin: 14px 0;
        line-height: 1.6;
    }
    .warning-callout {
        background-color: #2D1A05;
        border-left: 4px solid #D97706;
        border-radius: 4px;
        padding: 14px 18px;
        font-size: 0.88rem;
        color: #FDE68A;
        margin: 14px 0;
        line-height: 1.6;
    }

    /* Kenar Çubuğu */
    section[data-testid="stSidebar"] {
        background-color: #0B132B;
        border-right: 1px solid #1E293B;
    }

    /* Sekme Çubuğu */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #1E293B;
        padding: 6px;
        border-radius: 8px;
        border: 1px solid #334155;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        color: #94A3B8;
        font-weight: 500;
        padding: 10px 18px;
        font-size: 0.92rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0F172A !important;
        color: #38BDF8 !important;
        font-weight: 600 !important;
        border: 1px solid #334155;
    }

    /* Butonlar */
    .stButton > button {
        border-radius: 6px;
        font-weight: 500;
        border: 1px solid #334155;
    }
    </style>
    """


def render_cell_telemetry_card(cell: GridCell) -> str:
    """Seçili hücrenin detay dökümünü içeren kurumsal telemetri kartını oluşturur."""
    y1, y2, x1, x2 = cell.bounds
    cat = cell.impact_category or "Low"
    badge_class = {
        "High": "badge-high",
        "Medium": "badge-med",
        "Low": "badge-low",
    }.get(cat, "badge-low")

    cat_label = {
        "High": "YÜKSEK RİSK / ÖNCELİKLİ MÜDAHALE ALANI",
        "Medium": "ORTA DÜZEY ETKİ / TAKİP GEREKTİREN ALAN",
        "Low": "DÜŞÜK DÜZEY ETKİ / ASGARİ HASAR",
    }.get(cat, "TANIMSIZ")

    score_val = f"{cell.impact_score:.4f}" if cell.impact_score is not None else "0.0000"

    cat_desc = {
        "High": "Bu hücrede binaların ve ana ulaşım hatlarının önemli bir bölümü su altındadır. Tahliye ve arama-kurtarma ekiplerinin öncelikli yönlendirilmesi önerilir.",
        "Medium": "Bu hücrede kısmi su birikintisi, izole yol su baskını veya açık su temasları mevcuttur. Lojistik geçişlerde dikkatli olunmalıdır.",
        "Low": "Bu hücrede taşkın etkisi tespit edilmemiştir veya minimal düzeydedir. Yapılar ve yollar genel olarak kuru durumdadır.",
    }.get(cat, "")

    return f"""
    <div class="studio-card studio-card-active">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; border-bottom: 1px solid #334155; padding-bottom: 10px;">
            <div>
                <span style="font-size: 1.1rem; font-weight: 700; color: #F8FAFC;">
                    Hücre İnceleme Raporu: Satır {cell.row}, Sütun {cell.col}
                </span>
                <span style="font-size: 0.85rem; color: #94A3B8; margin-left: 10px; font-family: 'JetBrains Mono', monospace;">
                    [{y1}:{y2} Y, {x1}:{x2} X]
                </span>
            </div>
            <span class="{badge_class}">{cat_label}</span>
        </div>

        <div style="font-size: 0.88rem; color: #CBD5E1; margin-bottom: 14px; line-height: 1.5;">
            <b>Bölgesel Durum Değerlendirmesi:</b> {cat_desc}
        </div>

        <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 12px;">
            <div style="background-color: #0F172A; padding: 12px; border-radius: 6px; border: 1px solid #334155; text-align: center;">
                <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; margin-bottom: 4px;">Hesaplanan Etki Skoru</div>
                <div class="telemetry-num" style="font-size: 1.35rem; color: #38BDF8;">{score_val}</div>
                <div style="font-size: 0.72rem; color: #64748B;">Ağırlıklı Bileşik Skor</div>
            </div>
            <div style="background-color: #0F172A; padding: 12px; border-radius: 6px; border: 1px solid #334155; text-align: center;">
                <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; margin-bottom: 4px;">Su Basmış Bina Oranı</div>
                <div class="telemetry-num" style="font-size: 1.2rem; color: #FCA5A5;">%{cell.building_flooded_fraction*100:.2f}</div>
                <div style="font-size: 0.72rem; color: #64748B;">{cell.building_flooded_count:,} / {cell.pixel_count:,} piksel</div>
            </div>
            <div style="background-color: #0F172A; padding: 12px; border-radius: 6px; border: 1px solid #334155; text-align: center;">
                <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; margin-bottom: 4px;">Su Basmış Yol Oranı</div>
                <div class="telemetry-num" style="font-size: 1.2rem; color: #FCD34D;">%{cell.road_flooded_fraction*100:.2f}</div>
                <div style="font-size: 0.72rem; color: #64748B;">{cell.road_flooded_count:,} / {cell.pixel_count:,} piksel</div>
            </div>
            <div style="background-color: #0F172A; padding: 12px; border-radius: 6px; border: 1px solid #334155; text-align: center;">
                <div style="font-size: 0.75rem; color: #94A3B8; text-transform: uppercase; margin-bottom: 4px;">Açık Su Kütlesi Oranı</div>
                <div class="telemetry-num" style="font-size: 1.2rem; color: #6EE7B7;">%{cell.water_fraction*100:.2f}</div>
                <div style="font-size: 0.72rem; color: #64748B;">{cell.water_count:,} / {cell.pixel_count:,} piksel</div>
            </div>
        </div>
    </div>
    """
