"""FloodNet Sel Sonrası Hava Görüntüsü Analizi ve Bölgesel Karar Destek Sistemi.

Bu yazılım; sel afeti sonrasında çekilen hava fotoğraflarını derin öğrenme modelleri
ile analiz ederek su taşkınlarını, su altında kalan yapıları ve kapanan ulaşım
yollarını tespit etmek amacıyla geliştirilmiştir.

Modeller: U-Net v2 ve DeepLabV3+ (ResNet-50 ASPP).
Veri Tabanı: FloodNet Supervised v1.0 (10 Semantik Sınıf).
"""
from __future__ import annotations

import json
import cv2
import numpy as np
import streamlit as st

from src.analysis.grid import GridAnalyzer
from src.analysis.impact_scorer import (
    ImpactCategory,
    ImpactScorer,
    ImpactThresholds,
    ImpactWeights,
)
from src.config import FIGURES_DIR, REPORTS_DIR
from src.inference.predictor import FloodNetInferenceEngine, get_inference_engine
from src.visualization.overlay import (
    colorize_segmentation_mask,
    create_delta_impact_overlay,
    create_impact_overlay,
    generate_diff_map,
)
from src.visualization.ui_components import (
    get_studio_css,
    get_top_critical_cells,
    render_app_header,
    render_cell_telemetry_card,
    render_disclaimer_footer,
    render_risk_legend,
    render_section_header,
    render_summary_metrics_bar,
)

# -----------------------------------------------------------------------------
# 1. Sayfa Yapılandırması ve Tasarım Sistemi
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FloodNet — Sel Görüntüsü Analiz Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_studio_css(), unsafe_allow_html=True)


@st.cache_resource
def load_inference_engine() -> FloodNetInferenceEngine:
    """Derin öğrenme çıkarım motorunu belleğe yükler ve oturum boyunca önbellekte tutar."""
    return get_inference_engine()


engine = load_inference_engine()
device_label = "CUDA GPU" if engine.device.type == "cuda" else "CPU"

# -----------------------------------------------------------------------------
# 2. Sade Üst Başlık
# -----------------------------------------------------------------------------
st.markdown(render_app_header(device_label), unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Sol Parametre Paneli (Sidebar — Yalnızca İkincil / İnce Ayarlar)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-section-label" style="margin-top:0;">Öncelik Ağırlık Profili</div>', unsafe_allow_html=True)
    weight_profile_name = st.selectbox(
        "Ağırlık Profili",
        options=[
            "Can Güvenliği ve Arama-Kurtarma (Standart)",
            "Lojistik ve Tahliye Koridoru",
            "Eşit Ağırlıklı Dağılım (Nötr)",
            "Bina Baskınlığı Odaklı Risk",
            "Özel Ağırlık Belirleme",
        ],
        index=0,
        help="Su Kütlesi, Su Basmış Bina ve Su Basmış Yol oranlarının Sel Etki Skoruna katkısını belirler.",
    )

    if weight_profile_name == "Can Güvenliği ve Arama-Kurtarma (Standart)":
        weights = ImpactWeights(w_water=0.20, w_bld_flood=0.45, w_road_flood=0.35)
        st.markdown('<div class="sidebar-meta-line">Bina 0.45 · Yol 0.35 · Su 0.20</div>', unsafe_allow_html=True)
    elif weight_profile_name == "Lojistik ve Tahliye Koridoru":
        weights = ImpactWeights(w_water=0.15, w_bld_flood=0.35, w_road_flood=0.50)
        st.markdown('<div class="sidebar-meta-line">Yol 0.50 · Bina 0.35 · Su 0.15</div>', unsafe_allow_html=True)
    elif weight_profile_name == "Eşit Ağırlıklı Dağılım (Nötr)":
        weights = ImpactWeights(w_water=0.333, w_bld_flood=0.333, w_road_flood=0.334)
        st.markdown('<div class="sidebar-meta-line">Bina 0.33 · Yol 0.33 · Su 0.33</div>', unsafe_allow_html=True)
    elif weight_profile_name == "Bina Baskınlığı Odaklı Risk":
        weights = ImpactWeights(w_water=0.10, w_bld_flood=0.60, w_road_flood=0.30)
        st.markdown('<div class="sidebar-meta-line">Bina 0.60 · Yol 0.30 · Su 0.10</div>', unsafe_allow_html=True)
    else:
        w_bld = st.slider("Bina Baskını (w_bina)", 0.0, 1.0, 0.45, 0.05)
        w_road = st.slider("Yol Baskını (w_yol)", 0.0, 1.0, 0.35, 0.05)
        w_wat = max(0.0, round(1.0 - (w_bld + w_road), 4))
        st.markdown(f'<div class="sidebar-meta-line" style="color:#0369A1;">Hesaplanan Su (w_su): {w_wat:.2f}</div>', unsafe_allow_html=True)
        try:
            weights = ImpactWeights(w_water=w_wat, w_bld_flood=w_bld, w_road_flood=w_road)
        except ValueError as err:
            st.error(str(err))
            weights = ImpactWeights()

    st.markdown('<div class="sidebar-section-label">Risk Eşikleri</div>', unsafe_allow_html=True)
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        low_t = st.number_input("Düşük / Orta", min_value=0.05, max_value=0.30, value=0.15, step=0.05)
    with col_t2:
        high_t = st.number_input("Orta / Yüksek", min_value=0.30, max_value=0.70, value=0.40, step=0.05)

    thresholds = ImpactThresholds(low_threshold=low_t, high_threshold=high_t)
    st.markdown(
        f'<div class="sidebar-meta-line">Düşük &lt;{low_t:.2f} · Orta &lt;{high_t:.2f} · Yüksek &ge;{high_t:.2f}</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sidebar-section-label">Görselleştirme Katmanı</div>', unsafe_allow_html=True)
    overlay_alpha = st.slider(
        "Isı Haritası Saydamlığı",
        0.1,
        0.9,
        0.45,
        0.05,
        help="Orijinal hava fotoğrafı ile risk kaplaması arasındaki şeffaflık oranı.",
    )
    show_grid_lines = st.checkbox("Izgara sınırlarını göster", value=True)
    show_cell_labels = st.checkbox("Hücre skor etiketlerini göster", value=True)

# -----------------------------------------------------------------------------
# 4. Ana Sekmeler
# -----------------------------------------------------------------------------
tab_studio, tab_benchmark, tab_methodology = st.tabs(
    [
        "Analiz Çalışma Alanı",
        "Doğrulama ve Benchmark",
        "Metodoloji",
    ]
)

# =============================================================================
# SEKME 1: ANALİZ ÇALIŞMA ALANI
# =============================================================================
with tab_studio:
    # 1. Kompakt Üst Kontrol Şeridi (Görüntü, Model, Katman, Grid)
    col_src, col_model, col_view, col_grid = st.columns([1.6, 1.5, 1.4, 1.0])

    with col_src:
        img_source_type = st.radio(
            "Görüntü Kaynağı",
            ["Test Kümesi", "Dosya Yükle"],
            horizontal=True,
            help="FloodNet 448 resmi test görüntüsünden seçin veya kendi JPG/PNG hava fotoğrafınızı yükleyin.",
        )

    with col_model:
        model_choice = st.selectbox(
            "Segmentasyon Modeli",
            [
                "DeepLabV3+ (ResNet-50 ASPP)",
                "U-Net v2 (Hızlı Çıkarım)",
                "Çift Model Karşılaştırma Modu",
            ],
            index=0,
            help="DeepLabV3+ yüksek doğruluk sağlar; U-Net v2 daha kompakt ve hızlıdır.",
        )

    with col_view:
        view_mode = st.selectbox(
            "Çıktı Görünümü",
            [
                "Bölgesel Sel Etki Haritası",
                "10 Sınıflı Semantik Segmentasyon Maskesi",
                "Model Fark Haritası (|Δ Score|)",
            ],
            index=0,
        )

    with col_grid:
        grid_choice = st.selectbox(
            "Izgara Çözünürlüğü",
            options=[4, 8, 16],
            index=1,
            format_func=lambda x: f"{x}×{x} ({x*x} hücre)",
            help="512×512 görüntünün bölüneceği mekânsal hücre çözünürlüğü.",
        )

    # 2. Görüntü Seçimi veya Yükleme
    image_loaded = False
    sample_name = "Bilinmeyen"
    img_rgb: np.ndarray | None = None
    gt_mask: np.ndarray | None = None
    is_official_test = False

    if img_source_type == "Test Kümesi":
        sample_list = engine.list_test_samples()
        if not sample_list:
            st.error("Test görüntüsü dizini bulunamadı.")
        else:
            def format_stem_label(stem: str) -> str:
                tag_map = {
                    "10163": "10163 — Ağır Kentsel Su Baskını ve Yol Çökmesi",
                    "10164": "10164 — Yerleşim Alanı ve Mahsur Kalan Binalar",
                    "10174": "10174 — Geniş Su Kütlesi ve Ağaçlık Koridor",
                    "10188": "10188 — Kısmi Su Birikintisi ve Araç Yoğunluğu",
                    "10235": "10235 — Kırsal Ulaşım Yolu ve Çevre Taşkını",
                    "10320": "10320 — Karma Kentsel ve Altyapı Hasarı",
                }
                return tag_map.get(stem, f"Görüntü {stem}")

            popular_stems = ["10163", "10164", "10174", "10188", "10235", "10320"]
            default_idx = 0
            for fav in popular_stems:
                if fav in sample_list:
                    default_idx = sample_list.index(fav)
                    break

            selected_stem = st.selectbox(
                "Test Görüntüsü (448 örnek)",
                sample_list,
                index=default_idx,
                format_func=format_stem_label,
            )
            img_rgb, gt_mask = engine.load_test_sample(selected_stem)
            sample_name = selected_stem
            is_official_test = True
            image_loaded = True

    else:
        uploaded_file = st.file_uploader(
            "Hava Fotoğrafı Yükle (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
            help="Görüntü çıkarım için otomatik olarak 512×512 çözünürlüğe ölçeklenir.",
        )
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Yüklenen dosya geçerli bir görüntü olarak okunamadı.")
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                sample_name = uploaded_file.name
                gt_mask = None
                is_official_test = False
                image_loaded = True
        else:
            st.markdown(
                '<div class="info-callout">Analiz başlatmak için bir JPG/PNG hava fotoğrafı yükleyin veya <b>FloodNet Test Kümesi</b> kaynağını seçin.</div>',
                unsafe_allow_html=True,
            )

    # 3. Model Tahmini ve Izgara Analizi
    if image_loaded and img_rgb is not None:
        if "selected_cell_coord" not in st.session_state:
            st.session_state.selected_cell_coord = (0, 0)

        with st.spinner("Segmentasyon ve bölgesel etki analizi hesaplanıyor..."):
            analyzer = GridAnalyzer(grid_size=grid_choice)
            scorer = ImpactScorer(weights=weights, thresholds=thresholds)

            if "Karşılaştırma" in model_choice or view_mode == "Model Fark Haritası (|Δ Score|)":
                pred_unet, pred_deeplab = engine.predict_both(img_rgb)
                grid_unet = analyzer.analyze(pred_unet)
                grid_deeplab = analyzer.analyze(pred_deeplab)
                scorer.score_grid(grid_unet)
                scorer.score_grid(grid_deeplab)

                active_pred = pred_deeplab
                active_grid = grid_deeplab
            else:
                selected_model_key = "DeepLabV3+" if "DeepLab" in model_choice else "U-Net v2"
                active_pred = engine.predict(img_rgb, model_name=selected_model_key)
                active_grid = analyzer.analyze(active_pred)
                scorer.score_grid(active_grid)
                grid_unet, grid_deeplab = None, None

        # 4. Kompakt Analiz Özet Metrikleri
        st.markdown(render_summary_metrics_bar(active_grid), unsafe_allow_html=True)

        # 5. Sağ Tuval Çıktısını Hazırlama
        sel_r = min(st.session_state.selected_cell_coord[0], grid_choice - 1)
        sel_c = min(st.session_state.selected_cell_coord[1], grid_choice - 1)
        hl_coord = (sel_r, sel_c)

        if view_mode == "Bölgesel Sel Etki Haritası":
            right_canvas_img = create_impact_overlay(
                img_rgb,
                active_grid,
                alpha=overlay_alpha,
                show_grid=show_grid_lines,
                show_labels=show_cell_labels,
                highlight_cell=hl_coord,
            )
            right_title = f"Bölgesel Sel Etki Haritası ({grid_choice}×{grid_choice})"
            right_meta = f"Seçili hücre: [{hl_coord[0]}, {hl_coord[1]}]"

        elif view_mode == "10 Sınıflı Semantik Segmentasyon Maskesi":
            right_canvas_img = colorize_segmentation_mask(active_pred)
            right_title = "Semantik Segmentasyon Maskesi (10 Sınıf)"
            right_meta = model_choice.split(" (")[0]

        else:
            if grid_unet is None or grid_deeplab is None:
                pred_unet, pred_deeplab = engine.predict_both(img_rgb)
                grid_unet = analyzer.analyze(pred_unet)
                grid_deeplab = analyzer.analyze(pred_deeplab)
                scorer.score_grid(grid_unet)
                scorer.score_grid(grid_deeplab)

            right_canvas_img = create_delta_impact_overlay(
                img_rgb,
                grid_unet,
                grid_deeplab,
                alpha=overlay_alpha,
                show_grid=show_grid_lines,
                show_labels=show_cell_labels,
            )
            right_title = "Model Fark Haritası (|Δ Score|)"
            right_meta = "U-Net v2 vs DeepLabV3+"

        # 6. İki Geniş Görüntü Paneli
        col_c1, col_c2 = st.columns(2, gap="medium")
        with col_c1:
            st.markdown(
                f'<div class="canvas-title"><span>Orijinal Hava Görüntüsü</span>'
                f'<span class="canvas-meta">{sample_name} · {img_rgb.shape[1]}×{img_rgb.shape[0]} px</span></div>',
                unsafe_allow_html=True,
            )
            st.image(img_rgb, width="stretch")

        with col_c2:
            st.markdown(
                f'<div class="canvas-title"><span>{right_title}</span>'
                f'<span class="canvas-meta">{right_meta}</span></div>',
                unsafe_allow_html=True,
            )
            st.image(right_canvas_img, width="stretch")

        # 7. Risk Lejant Şeridi
        st.markdown(render_risk_legend(low_t, high_t), unsafe_allow_html=True)

        # 8. Bölgesel Analiz ve Öncelikli Hücreler
        top_cells = get_top_critical_cells(active_grid, top_k=5)
        st.markdown(
            render_section_header(
                "Bölgesel Analiz ve Hücre Detayları",
                "En yüksek etki skoruna sahip öncelikli hücreler",
            ),
            unsafe_allow_html=True,
        )

        if top_cells:
            cols_top = st.columns(len(top_cells))
            for idx, c in enumerate(top_cells):
                with cols_top[idx]:
                    cat_tr = {"High": "Yüksek", "Medium": "Orta", "Low": "Düşük"}.get(c.impact_category or "Low", "Düşük")
                    is_selected = (c.row, c.col) == hl_coord
                    btn_label = f"Hücre [{c.row}, {c.col}]\n{c.impact_score:.3f} · {cat_tr}"
                    if st.button(
                        btn_label,
                        key=f"btn_cell_{c.row}_{c.col}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state.selected_cell_coord = (c.row, c.col)
                        st.rerun()

        # Seçili Hücre Telemetri Kartı
        active_cell = active_grid.get_cell(sel_r, sel_c)
        st.markdown(render_cell_telemetry_card(active_cell), unsafe_allow_html=True)

        # Manuel Hücre Seçici
        with st.expander("Farklı bir hücre seç (Satır / Sütun)", expanded=False):
            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                man_row = st.selectbox("Satır", list(range(grid_choice)), index=sel_r)
            with col_sel2:
                man_col = st.selectbox("Sütun", list(range(grid_choice)), index=sel_c)
            if (man_row, man_col) != hl_coord:
                st.session_state.selected_cell_coord = (man_row, man_col)
                st.rerun()

        # 9. Ground Truth Doğrulama Paneli
        if is_official_test and gt_mask is not None:
            with st.expander("Zemin Gerçeği (Ground Truth) Karşılaştırması", expanded=False):
                col_g1, col_g2, col_g3 = st.columns([1.2, 1.2, 1.0])
                with col_g1:
                    st.markdown('<div class="canvas-title"><span>Ground Truth Maskesi</span></div>', unsafe_allow_html=True)
                    st.image(colorize_segmentation_mask(gt_mask), width="stretch")
                with col_g2:
                    st.markdown(
                        '<div class="canvas-title"><span>Piksel Hata Haritası</span>'
                        '<span class="canvas-meta">Gri: Doğru · Kırmızı: Hatalı</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.image(generate_diff_map(active_pred, gt_mask), width="stretch")
                with col_g3:
                    single_acc = float((active_pred == gt_mask).mean() * 100)
                    st.metric("Piksel Doğruluğu", f"%{single_acc:.2f}")

                    water_inter = int(((active_pred == 5) & (gt_mask == 5)).sum())
                    water_union = int(((active_pred == 5) | (gt_mask == 5)).sum())
                    w_iou = f"%{water_inter / water_union * 100:.1f}" if water_union > 0 else "Mevcut Değil"
                    st.metric("Açık Su IoU", w_iou)

                    bld_inter = int(((active_pred == 1) & (gt_mask == 1)).sum())
                    bld_union = int(((active_pred == 1) | (gt_mask == 1)).sum())
                    b_iou = f"%{bld_inter / bld_union * 100:.1f}" if bld_union > 0 else "Mevcut Değil"
                    st.metric("Su Basmış Bina IoU", b_iou)
        else:
            st.markdown(
                '<div class="info-callout">Harici yüklenen görüntülerde zemin gerçeği (Ground Truth) etiketi bulunmadığından piksel doğruluk metrikleri ve hata haritası devre dışıdır.</div>',
                unsafe_allow_html=True,
            )

        # 10. Rapor Dışa Aktarma
        st.markdown(
            render_section_header("Rapor Dışa Aktarma", "Yapılandırılmış analiz çıktıları"),
            unsafe_allow_html=True,
        )

        rep_model_name = "DeepLabV3+" if "DeepLab" in model_choice else "U-Net v2"
        scores_arr = [c.impact_score for c in active_grid.cells if c.impact_score is not None]
        mean_score = float(np.mean(scores_arr)) if scores_arr else 0.0

        report_json = {
            "image_name": sample_name,
            "is_official_test_sample": is_official_test,
            "model_name": rep_model_name,
            "grid_size": f"{grid_choice}x{grid_choice}",
            "weights": {
                "water": weights.w_water,
                "building_flooded": weights.w_bld_flood,
                "road_flooded": weights.w_road_flood,
            },
            "thresholds": {
                "low": thresholds.low_threshold,
                "high": thresholds.high_threshold,
            },
            "summary": {
                "total_cells": len(active_grid.cells),
                "high_risk_cells": sum(1 for c in active_grid.cells if c.impact_category == ImpactCategory.HIGH.value),
                "medium_risk_cells": sum(1 for c in active_grid.cells if c.impact_category == ImpactCategory.MEDIUM.value),
                "low_risk_cells": sum(1 for c in active_grid.cells if c.impact_category == ImpactCategory.LOW.value),
                "mean_impact_score": round(mean_score, 4),
            },
            "cells": [c.to_dict() for c in active_grid.cells],
            "disclaimer": "Bu rapor hava fotoğraflarındaki semantik segmentasyon piksellerine dayalı göreli bir afet önceliklendirme göstergesidir. Gerçek bina çökme hasarını veya yol fiziksel durumunu garanti etmez.",
        }
        json_output = json.dumps(report_json, indent=2, ensure_ascii=False)

        md_output = f"""# Sel Bölgesel Etki ve Durum Değerlendirme Raporu

**İncelenen Dosya:** `{sample_name}`  
**Kullanılan Model:** `{rep_model_name}`  
**Mekânsal Izgara Çözünürlüğü:** `{grid_choice}x{grid_choice} ({grid_choice*grid_choice} Hücre)`  
**Ağırlık Dağılımı:** Su Kütlesi={weights.w_water}, Su Basmış Bina={weights.w_bld_flood}, Su Basmış Yol={weights.w_road_flood}  
**Risk Eşik Değerleri:** Düşük < {thresholds.low_threshold}, Yüksek >= {thresholds.high_threshold}  

---

## 1. Analiz Genel Özeti
- **Toplam İncelenen Hücre Sayısı:** {report_json['summary']['total_cells']}
- **Yüksek Öncelikli (Acil Müdahale) Hücre Sayısı:** {report_json['summary']['high_risk_cells']}
- **Orta Düzey Riskli Hücre Sayısı:** {report_json['summary']['medium_risk_cells']}
- **Düşük Riskli (Minimal Hasar) Hücre Sayısı:** {report_json['summary']['low_risk_cells']}
- **Görüntü Genel Ortalama Etki Skoru:** {report_json['summary']['mean_impact_score']:.4f}

---

## 2. Metodolojik ve Yasal Beyan
Bu rapor resmi bir hasar tespit tutanağı veya can kaybı raporu niteliğinde değildir.
Hava fotoğrafları üzerindeki su piksellerinin dağılımına dayalı **göreli bir karar destek ve operasyonel önceliklendirme modelidir**.
"""

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                label="JSON Veri Raporunu İndir",
                data=json_output,
                file_name=f"flood_report_{sample_name}_{rep_model_name}.json",
                mime="application/json",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                label="Markdown Durum Raporunu İndir",
                data=md_output,
                file_name=f"flood_report_{sample_name}_{rep_model_name}.md",
                mime="text/markdown",
                width="stretch",
            )

        # 11. Sade Alt Sorumluluk Notu
        st.markdown(render_disclaimer_footer(), unsafe_allow_html=True)

# =============================================================================
# SEKME 2: DOĞRULAMA VE BENCHMARK
# =============================================================================
with tab_benchmark:
    st.markdown(
        '<div class="info-callout">Bu bölümdeki değerler FloodNet Supervised v1.0 bağımsız test kümesindeki <b>448 görüntünün tamamı (28,672 adet 8×8 hücre)</b> üzerinden ölçülen doğrulanmış test sonuçlarıdır.</div>',
        unsafe_allow_html=True,
    )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("DeepLabV3+ mIoU", "%63.75", delta="+19.10% (U-Net v2'ye göre)", delta_color="off")
    col_m2.metric("U-Net v2 mIoU", "%44.65", delta="7.76M parametre", delta_color="off")
    col_m3.metric("Spearman Sıra Korelasyonu", "0.8744", delta="DeepLabV3+ (8×8)", delta_color="off")
    col_m4.metric("Cohen's Kappa", "0.8015", delta="DeepLabV3+ (8×8)", delta_color="off")

    tab_b1, tab_b2 = st.tabs(["Piksel Düzeyinde Metrikler", "Bölgesel Izgara Doğrulaması (4×4, 8×8, 16×16)"])

    with tab_b1:
        st.markdown(
            """
            | Metrik / Sınıf | U-Net v2 | DeepLabV3+ | Fark | Açıklama |
            | :--- | :---: | :---: | :---: | :--- |
            | **Genel Piksel Doğruluğu** | %76.12 | **%86.91** | +10.79% | Doğru sınıflandırılan piksellerin oranı |
            | **Ortalama IoU (10 Sınıf)** | %44.65 | **%63.75** | **+19.10%** | Arka Plan dahil 10 sınıf ortalaması |
            | **Ortalama IoU (9 Sınıf)** | %49.61 | **%69.15** | +19.54% | Arka Plan hariç 9 tanımlı sınıf |
            | **Ortalama Dice / F1** | %58.96 | **%75.86** | +16.90% | Hassasiyet ve duyarlılık harmonik ortalaması |
            | **Su Basmış Bina IoU** | %61.23 | **%68.69** | +7.46% | Building-Flooded sınıf başarımı |
            | **Su Basmış Yol IoU** | %32.56 | **%53.06** | **+20.50%** | Road-Flooded doğrusal yol başarımı |
            | **Açık Su Kütlesi IoU** | %51.82 | **%66.91** | +15.09% | Water sınıf başarımı |
            """
        )

    with tab_b2:
        csv_path = REPORTS_DIR / "stage5_model_comparison.csv"
        if csv_path.exists():
            import pandas as pd
            df_comp = pd.read_csv(csv_path)
            st.dataframe(df_comp, width="stretch", hide_index=True)

        fig_path = FIGURES_DIR / "regional_model_comparison.png"
        if fig_path.exists():
            st.image(
                str(fig_path),
                caption="448 Test Görüntüsü Üzerinde Bölgesel Model Karşılaştırması (MAE, Cohen's Kappa, Sınıf Hataları, Ağırlık Hassasiyeti)",
                width="stretch",
            )

# =============================================================================
# SEKME 3: METODOLOJİ
# =============================================================================
with tab_methodology:
    col_r1, col_r2 = st.columns(2, gap="large")

    with col_r1:
        st.markdown(
            """
            #### Veri Kümesi ve 10 Semantik Sınıf
            Eğitim ve test süreçleri FloodNet Supervised v1.0 veri kümesi (1.445 eğitim, 450 doğrulama, 448 test) üzerinde yürütülmüştür:
            - **0. Arka Plan (Background):** Tanımsız / sınıflandırılmamış alanlar
            - **1. Su Basmış Bina (Building-Flooded):** Su altında kalan veya suyla temaslı yapılar
            - **2. Kuru Bina (Building-Non-Flooded):** Taşkından etkilenmemiş yapılar
            - **3. Su Basmış Yol (Road-Flooded):** Su altında kalmış ulaşım yolları
            - **4. Kuru Yol (Road-Non-Flooded):** Açık ulaşım yolları
            - **5. Açık Su (Water):** Nehir, gölet, kanal ve taşkın su kütleleri
            - **6. Ağaç (Tree):** Ağaçlık alanlar
            - **7. Araç (Vehicle):** Motorlu taşıtlar
            - **8. Havuz (Pool):** Yüzme havuzları
            - **9. Çim / Toprak (Grass):** Çayır ve açık araziler

            #### Derin Öğrenme Modelleri
            - **U-Net v2:** Atlama bağlantılı (skip-connection) 4 seviyeli konvolüsyonel enkoder-dekoder ağı (7.76M parametre).
            - **DeepLabV3+:** ResNet-50 omurgası, Atrous Spatial Pyramid Pooling (ASPP) ve düşük seviyeli özellik füzyonuna sahip segmentasyon ağı (40.35M parametre).
            """
        )

    with col_r2:
        st.markdown(
            """
            #### Sel Etki Skoru Formülasyonu
            Segmentasyon maskesi düzenli ızgara hücrelerine bölünür; her hücredeki kritik sınıf oranları ağırlıklandırılır:

            $$\\text{Skor} = (w_{\\text{su}} \\cdot f_{\\text{su}}) + (w_{\\text{bina}} \\cdot f_{\\text{bina\\_baskını}}) + (w_{\\text{yol}} \\cdot f_{\\text{yol\\_baskını}})$$

            - $f_{\\text{su}}, f_{\\text{bina\\_baskını}}, f_{\\text{yol\\_baskını}} \\in [0, 1]$: Hücre içi piksel oranları
            - $w_{\\text{su}} + w_{\\text{bina}} + w_{\\text{yol}} = 1.0$ (Standart profil: $0.20, 0.45, 0.35$)

            #### Varsayılan Risk Eşikleri
            - **Düşük Risk:** $\\text{Skor} < 0.15$
            - **Orta Risk:** $0.15 \\le \\text{Skor} < 0.40$
            - **Yüksek Risk:** $\\text{Skor} \\ge 0.40$
            """
        )
