"""FloodNet — Hava Görüntülerinden Sel Etkisinin Analizi ve Bölgesel Önceliklendirme.

Modeller: U-Net v2 (4 seviyeli standart U-Net, 7.76M parametre) ve
DeepLabV3+ (ResNet-50 + ASPP, 40.35M parametre).
Veri Tabanı: FloodNet Supervised v1.0 (10 Semantik Sınıf).
"""
from __future__ import annotations

import hashlib
import cv2
import numpy as np
import streamlit as st

from src.analysis.grid import GridAnalyzer
from src.analysis.impact_scorer import (
    ImpactScorer,
    ImpactThresholds,
    ImpactWeights,
)
from src.config import FIGURES_DIR
from src.inference.predictor import FloodNetInferenceEngine, get_inference_engine
from src.visualization.overlay import (
    colorize_segmentation_mask,
    create_delta_impact_overlay,
    create_impact_overlay,
    generate_diff_map,
)
from src.visualization.report_builder import (
    build_analysis_report_dict,
    build_analysis_report_json,
    build_analysis_report_markdown,
    load_benchmark_data,
    sanitize_filename_part,
    summarize_grid,
)
from src.visualization.ui_components import (
    get_studio_css,
    get_top_critical_cells,
    render_app_header,
    render_cell_telemetry_card,
    render_delta_legend,
    render_disclaimer_footer,
    render_risk_legend,
    render_section_header,
    render_segmentation_legend,
    render_summary_metrics_bar,
)

# -----------------------------------------------------------------------------
# 1. Sayfa Yapılandırması ve Açık Tasarım Sistemi
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FloodNet — Sel Etkisi Analizi",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(get_studio_css(), unsafe_allow_html=True)


@st.cache_resource
def load_inference_engine() -> FloodNetInferenceEngine:
    """Derin öğrenme çıkarım motorunu oturum boyunca bellekte önbellekler."""
    return get_inference_engine()


@st.cache_data
def get_benchmark_summary() -> dict:
    """Doğrulanmış resmi JSON/CSV benchmark metriklerini diskten yükler."""
    return load_benchmark_data()


def predict_cached(
    engine: FloodNetInferenceEngine,
    img_rgb: np.ndarray,
    image_key: str,
    model_key: str,
) -> np.ndarray:
    """Aynı görüntü ve model için tekrar çıkarım yapılmasını önler."""
    cache: dict[tuple[str, str], np.ndarray] = st.session_state.setdefault("pred_cache", {})
    key = (image_key, model_key)
    if key not in cache:
        if len(cache) >= 16:
            cache.clear()
        cache[key] = engine.predict(img_rgb, model_name=model_key)
    return cache[key]


engine = load_inference_engine()
device_label = "CUDA GPU" if engine.device.type == "cuda" else "CPU"

# -----------------------------------------------------------------------------
# 2. Sade Üst Başlık
# -----------------------------------------------------------------------------
st.markdown(render_app_header(device_label), unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 3. Ana Sekmeler
# -----------------------------------------------------------------------------
tab_analysis, tab_benchmark, tab_method = st.tabs(
    [
        "Analiz",
        "Model Karşılaştırması",
        "Yöntem",
    ]
)

# =============================================================================
# SEKME 1: ANALİZ (ANA EKRAN)
# =============================================================================
with tab_analysis:
    # 1. Temel Kontrol Şeridi
    col_src, col_model, col_grid, col_view = st.columns([1.4, 1.5, 1.0, 1.5])

    with col_src:
        img_source_type = st.radio(
            "Görüntü Kaynağı",
            ["Test Kümesi", "Dosya Yükle"],
            horizontal=True,
        )

    with col_model:
        model_choice = st.selectbox(
            "Segmentasyon Modeli",
            [
                "DeepLabV3+",
                "U-Net v2",
                "Çift Model Karşılaştırma",
            ],
            index=0,
        )

    with col_grid:
        grid_choice = st.selectbox(
            "Izgara Çözünürlüğü",
            options=[4, 8, 16],
            index=1,
            format_func=lambda x: f"{x}×{x}",
        )

    with col_view:
        view_mode = st.selectbox(
            "Çıktı Görünümü",
            [
                "Bölgesel Sel Etki Haritası",
                "Semantik Segmentasyon (10 Sınıf)",
                "Model Fark Haritası",
            ],
            index=0,
        )

    # 2. Görüntü Seçimi veya Yükleme
    image_loaded = False
    sample_name = ""
    image_key = ""
    img_rgb: np.ndarray | None = None
    gt_mask: np.ndarray | None = None
    is_official_test = False

    if img_source_type == "Test Kümesi":
        sample_list = engine.list_test_samples()
        if not sample_list:
            st.error("Test görüntüsü dizini bulunamadı.")
        else:
            default_idx = sample_list.index("10163") if "10163" in sample_list else 0
            selected_stem = st.selectbox(
                "Görüntü Seçimi (FloodNet Test Kümesi — 448 görüntü)",
                sample_list,
                index=default_idx,
                format_func=lambda stem: f"Görüntü {stem}",
            )
            img_rgb, gt_mask = engine.load_test_sample(selected_stem)
            sample_name = selected_stem
            image_key = f"test:{selected_stem}"
            is_official_test = True
            image_loaded = True
    else:
        uploaded_file = st.file_uploader(
            "Hava Fotoğrafı Yükle (JPG / PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Yüklenen dosya geçerli bir görüntü olarak okunamadı.")
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                sample_name = uploaded_file.name
                digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
                image_key = f"upload:{digest}"
                gt_mask = None
                is_official_test = False
                image_loaded = True
        else:
            st.markdown(
                '<div class="info-callout">Analiz başlatmak için JPG veya PNG formatında bir hava görüntüsü yükleyin ya da <b>Test Kümesi</b> kaynağını seçin.</div>',
                unsafe_allow_html=True,
            )

    # 3. Gelişmiş Ayarlar (Varsayılan Olarak Kapalı)
    with st.expander("Gelişmiş Ayarlar", expanded=False):
        adv_col1, adv_col2 = st.columns(2, gap="large")

        with adv_col1:
            weight_profile_name = st.selectbox(
                "Ağırlık Profili",
                options=[
                    "Can Güvenliği ve Arama-Kurtarma (Varsayılan)",
                    "Lojistik ve Tahliye Koridoru",
                    "Eşit Ağırlıklı Dağılım",
                    "Bina Baskınlığı Odaklı Risk",
                    "Özel Ağırlık",
                ],
                index=0,
            )

            if weight_profile_name == "Can Güvenliği ve Arama-Kurtarma (Varsayılan)":
                weights = ImpactWeights(w_water=0.20, w_bld_flood=0.45, w_road_flood=0.35)
            elif weight_profile_name == "Lojistik ve Tahliye Koridoru":
                weights = ImpactWeights(w_water=0.15, w_bld_flood=0.35, w_road_flood=0.50)
            elif weight_profile_name == "Eşit Ağırlıklı Dağılım":
                weights = ImpactWeights(w_water=0.333, w_bld_flood=0.333, w_road_flood=0.334)
            elif weight_profile_name == "Bina Baskınlığı Odaklı Risk":
                weights = ImpactWeights(w_water=0.10, w_bld_flood=0.60, w_road_flood=0.30)
            else:
                w_bld = st.slider("Su Basmış Bina Ağırlığı", 0.0, 1.0, 0.45, 0.05)
                max_road = round(max(0.0, 1.0 - w_bld), 2)
                default_road = min(0.35, max_road)
                w_road = (
                    st.slider("Su Basmış Yol Ağırlığı", 0.0, max_road, default_road, 0.05)
                    if max_road > 0.0
                    else 0.0
                )
                w_wat = round(max(0.0, 1.0 - w_bld - w_road), 4)
                st.caption(f"Açık Su Ağırlığı (otomatik): {w_wat:.2f}")
                weights = ImpactWeights(w_water=w_wat, w_bld_flood=w_bld, w_road_flood=w_road)

            th_c1, th_c2 = st.columns(2)
            with th_c1:
                low_t = st.number_input("Düşük / Orta Eşiği", min_value=0.05, max_value=0.35, value=0.15, step=0.05)
            with th_c2:
                min_high = round(min(0.70, low_t + 0.05), 2)
                default_high = max(0.40, min_high)
                high_t = st.number_input("Orta / Yüksek Eşiği", min_value=min_high, max_value=0.75, value=default_high, step=0.05)
            thresholds = ImpactThresholds(low_threshold=low_t, high_threshold=high_t)

        with adv_col2:
            overlay_alpha = st.slider("Isı Haritası Saydamlığı", 0.10, 0.90, 0.45, 0.05)
            show_grid_lines = st.checkbox("Izgara çizgilerini göster", value=True)
            show_cell_labels = st.checkbox("Hücre skor etiketlerini göster", value=True)

    # 4. Analiz Akışı
    if image_loaded and img_rgb is not None:
        is_comparison_mode = model_choice == "Çift Model Karşılaştırma"
        needs_both = is_comparison_mode or view_mode == "Model Fark Haritası"

        analyzer = GridAnalyzer(grid_size=grid_choice)
        scorer = ImpactScorer(weights=weights, thresholds=thresholds)

        with st.spinner("Analiz hesaplanıyor..."):
            pred_deeplab: np.ndarray | None = None
            pred_unet: np.ndarray | None = None
            grid_deeplab = None
            grid_unet = None

            if needs_both:
                pred_unet = predict_cached(engine, img_rgb, image_key, "U-Net v2")
                pred_deeplab = predict_cached(engine, img_rgb, image_key, "DeepLabV3+")
                grid_unet = scorer.score_grid(analyzer.analyze(pred_unet))
                grid_deeplab = scorer.score_grid(analyzer.analyze(pred_deeplab))
                active_pred = pred_deeplab
                active_grid = grid_deeplab
                active_model_label = "DeepLabV3+ & U-Net v2" if is_comparison_mode else model_choice
            else:
                active_pred = predict_cached(engine, img_rgb, image_key, model_choice)
                active_grid = scorer.score_grid(analyzer.analyze(active_pred))
                active_model_label = model_choice

        # Öncelikli 3 hücre ve seçili hücre durumu
        top_cells = get_top_critical_cells(active_grid, top_k=3)
        state_sig = f"{image_key}:{grid_choice}:{active_model_label}"
        if st.session_state.get("last_state_sig") != state_sig:
            st.session_state["last_state_sig"] = state_sig
            st.session_state["selected_cell_coord"] = (
                (top_cells[0].row, top_cells[0].col) if top_cells else (0, 0)
            )

        sel_r = min(st.session_state["selected_cell_coord"][0], grid_choice - 1)
        sel_c = min(st.session_state["selected_cell_coord"][1], grid_choice - 1)
        hl_coord = (sel_r, sel_c)

        # 5. Analiz Özeti (3 Temel Gösterge)
        st.markdown(render_summary_metrics_bar(active_grid), unsafe_allow_html=True)

        if is_comparison_mode and grid_deeplab is not None and grid_unet is not None and pred_deeplab is not None and pred_unet is not None:
            dl_sum = summarize_grid(grid_deeplab)
            un_sum = summarize_grid(grid_unet)
            pixel_agree = float((pred_deeplab == pred_unet).mean() * 100.0)
            st.markdown(
                f'<div class="info-callout">'
                f'<b>Çift Model Özeti:</b> DeepLabV3+ Ortalama Skor: <b>{dl_sum["mean_impact_score"]:.4f}</b> ({dl_sum["high_risk_cells"]} yüksek risk) · '
                f'U-Net v2 Ortalama Skor: <b>{un_sum["mean_impact_score"]:.4f}</b> ({un_sum["high_risk_cells"]} yüksek risk) · '
                f'Piksel Uyumu: <b>%{pixel_agree:.1f}</b>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 6. Görsel Analiz Alanı
        if is_comparison_mode and grid_deeplab is not None and grid_unet is not None and pred_deeplab is not None and pred_unet is not None:
            # Çift model modunda her iki modelin çıktısı yan yana gösterilir
            if view_mode == "Semantik Segmentasyon (10 Sınıf)":
                dl_vis = colorize_segmentation_mask(pred_deeplab)
                un_vis = colorize_segmentation_mask(pred_unet)
                vis_suffix = "Semantik Segmentasyon"
            else:
                dl_vis = create_impact_overlay(
                    img_rgb,
                    grid_deeplab,
                    alpha=overlay_alpha,
                    show_grid=show_grid_lines,
                    show_labels=show_cell_labels,
                    highlight_cell=hl_coord,
                )
                un_vis = create_impact_overlay(
                    img_rgb,
                    grid_unet,
                    alpha=overlay_alpha,
                    show_grid=show_grid_lines,
                    show_labels=show_cell_labels,
                    highlight_cell=hl_coord,
                )
                vis_suffix = "Sel Etki Haritası"

            delta_vis = create_delta_impact_overlay(
                img_rgb,
                grid_unet,
                grid_deeplab,
                alpha=overlay_alpha,
                show_grid=show_grid_lines,
                show_labels=show_cell_labels,
            )

            if view_mode == "Model Fark Haritası":
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown('<div class="canvas-title"><span>Orijinal Hava Görüntüsü</span></div>', unsafe_allow_html=True)
                    st.image(img_rgb, width="stretch")
                with c2:
                    st.markdown('<div class="canvas-title"><span>Model Fark Haritası (|Δ Score|)</span></div>', unsafe_allow_html=True)
                    st.image(delta_vis, width="stretch")
                st.markdown(render_delta_legend(), unsafe_allow_html=True)

                c3, c4 = st.columns(2, gap="medium")
                with c3:
                    st.markdown('<div class="canvas-title"><span>DeepLabV3+ — Sel Etki Haritası</span></div>', unsafe_allow_html=True)
                    st.image(dl_vis, width="stretch")
                with c4:
                    st.markdown('<div class="canvas-title"><span>U-Net v2 — Sel Etki Haritası</span></div>', unsafe_allow_html=True)
                    st.image(un_vis, width="stretch")
                st.markdown(render_risk_legend(low_t, high_t), unsafe_allow_html=True)
            else:
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    st.markdown(f'<div class="canvas-title"><span>DeepLabV3+ — {vis_suffix}</span></div>', unsafe_allow_html=True)
                    st.image(dl_vis, width="stretch")
                with c2:
                    st.markdown(f'<div class="canvas-title"><span>U-Net v2 — {vis_suffix}</span></div>', unsafe_allow_html=True)
                    st.image(un_vis, width="stretch")

                if view_mode == "Semantik Segmentasyon (10 Sınıf)":
                    st.markdown(render_segmentation_legend(), unsafe_allow_html=True)
                else:
                    st.markdown(render_risk_legend(low_t, high_t), unsafe_allow_html=True)

                with st.expander("Orijinal Görüntü ve Model Fark Haritası", expanded=False):
                    c3, c4 = st.columns(2, gap="medium")
                    with c3:
                        st.markdown('<div class="canvas-title"><span>Orijinal Hava Görüntüsü</span></div>', unsafe_allow_html=True)
                        st.image(img_rgb, width="stretch")
                    with c4:
                        st.markdown('<div class="canvas-title"><span>Model Fark Haritası (|Δ Score|)</span></div>', unsafe_allow_html=True)
                        st.image(delta_vis, width="stretch")
                    st.markdown(render_delta_legend(), unsafe_allow_html=True)
        else:
            # Tekli model görünümü: Yalnızca iki büyük görsel (Orijinal + Analiz Sonucu)
            if view_mode == "Bölgesel Sel Etki Haritası":
                right_img = create_impact_overlay(
                    img_rgb,
                    active_grid,
                    alpha=overlay_alpha,
                    show_grid=show_grid_lines,
                    show_labels=show_cell_labels,
                    highlight_cell=hl_coord,
                )
                right_label = "Analiz Sonucu — Bölgesel Sel Etki Haritası"
                legend_html = render_risk_legend(low_t, high_t)
            elif view_mode == "Semantik Segmentasyon (10 Sınıf)":
                right_img = colorize_segmentation_mask(active_pred)
                right_label = "Analiz Sonucu — Semantik Segmentasyon"
                legend_html = render_segmentation_legend()
            else:
                assert grid_unet is not None and grid_deeplab is not None
                right_img = create_delta_impact_overlay(
                    img_rgb,
                    grid_unet,
                    grid_deeplab,
                    alpha=overlay_alpha,
                    show_grid=show_grid_lines,
                    show_labels=show_cell_labels,
                )
                right_label = "Analiz Sonucu — Model Fark Haritası"
                legend_html = render_delta_legend()

            col_l, col_r = st.columns(2, gap="medium")
            with col_l:
                st.markdown('<div class="canvas-title"><span>Orijinal Hava Görüntüsü</span></div>', unsafe_allow_html=True)
                st.image(img_rgb, width="stretch")
            with col_r:
                st.markdown(f'<div class="canvas-title"><span>{right_label}</span></div>', unsafe_allow_html=True)
                st.image(right_img, width="stretch")

            st.markdown(legend_html, unsafe_allow_html=True)

        # 7. Bölgesel Analiz (En Yüksek Öncelikli 3 Hücre + Sade Hücre Detayı)
        st.markdown(
            render_section_header("Öncelikli Bölgeler", "Detay görmek için bir hücre seçin"),
            unsafe_allow_html=True,
        )

        if top_cells:
            cols_top = st.columns(len(top_cells))
            for idx, c in enumerate(top_cells):
                with cols_top[idx]:
                    is_selected = (c.row, c.col) == hl_coord
                    btn_label = f"Hücre [{c.row}, {c.col}] · Skor {c.impact_score:.3f}"
                    if st.button(
                        btn_label,
                        key=f"btn_cell_{c.row}_{c.col}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state["selected_cell_coord"] = (c.row, c.col)
                        st.rerun()
        else:
            st.caption("Bu görüntüde sıfırın üzerinde etki skoru taşıyan hücre tespit edilmedi.")

        active_cell = active_grid.get_cell(sel_r, sel_c)
        st.markdown(render_cell_telemetry_card(active_cell), unsafe_allow_html=True)

        # İsteğe Bağlı Teknik Ayrıntılar ve Manuel Hücre Seçimi
        with st.expander("Teknik Hücre Ayrıntıları ve Manuel Seçim", expanded=False):
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                man_row = st.selectbox("Satır", list(range(grid_choice)), index=sel_r)
            with m_col2:
                man_col = st.selectbox("Sütun", list(range(grid_choice)), index=sel_c)
            if (man_row, man_col) != hl_coord:
                st.session_state["selected_cell_coord"] = (man_row, man_col)
                st.rerun()

            y1, y2, x1, x2 = active_cell.bounds
            st.caption(
                f"Hücre [{active_cell.row}, {active_cell.col}] piksel sınırları: "
                f"Y [{y1}:{y2}], X [{x1}:{x2}] · Toplam {active_cell.pixel_count:,} piksel · "
                f"Su Basmış Bina: {active_cell.building_flooded_count:,} px · "
                f"Su Basmış Yol: {active_cell.road_flooded_count:,} px · "
                f"Açık Su: {active_cell.water_count:,} px"
            )

        # 8. Zemin Gerçeği (Ground Truth) — Yalnızca Resmi Test Kümesinde ve Kapalı
        if is_official_test and gt_mask is not None:
            with st.expander("Zemin Gerçeği (Ground Truth) Doğrulaması", expanded=False):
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
                    single_acc = float((active_pred == gt_mask).mean() * 100.0)
                    st.metric("Piksel Doğruluğu", f"%{single_acc:.2f}")

                    water_inter = int(((active_pred == 5) & (gt_mask == 5)).sum())
                    water_union = int(((active_pred == 5) | (gt_mask == 5)).sum())
                    st.metric("Açık Su IoU", f"%{water_inter / water_union * 100:.1f}" if water_union > 0 else "Yok")

                    bld_inter = int(((active_pred == 1) & (gt_mask == 1)).sum())
                    bld_union = int(((active_pred == 1) | (gt_mask == 1)).sum())
                    st.metric("Su Basmış Bina IoU", f"%{bld_inter / bld_union * 100:.1f}" if bld_union > 0 else "Yok")

        # 9. Rapor Dışa Aktarma
        st.markdown(render_section_header("Rapor İndirme"), unsafe_allow_html=True)

        report_dict = build_analysis_report_dict(
            image_name=sample_name,
            is_official_test_sample=is_official_test,
            model_name=active_model_label,
            grid_choice=grid_choice,
            weights=weights,
            thresholds=thresholds,
            active_grid=active_grid,
            comparison_mode=is_comparison_mode,
            grid_deeplab=grid_deeplab,
            grid_unet=grid_unet,
            pred_deeplab=pred_deeplab,
            pred_unet=pred_unet,
        )
        json_output = build_analysis_report_json(report_dict)
        md_output = build_analysis_report_markdown(report_dict)

        safe_img = sanitize_filename_part(sample_name)
        safe_model = (
            "Cift_Model"
            if is_comparison_mode
            else ("DeepLabV3Plus" if active_model_label == "DeepLabV3+" else "UNet_v2")
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                label="JSON Veri Raporunu İndir",
                data=json_output.encode("utf-8"),
                file_name=f"flood_report_{safe_img}_{safe_model}.json",
                mime="application/json",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                label="Markdown Durum Raporunu İndir",
                data=md_output.encode("utf-8"),
                file_name=f"flood_report_{safe_img}_{safe_model}.md",
                mime="text/markdown",
                width="stretch",
            )

        # 10. Tek Satırlık Metodolojik Dipnot
        st.markdown(render_disclaimer_footer(), unsafe_allow_html=True)

# =============================================================================
# SEKME 2: MODEL KARŞILAŞTIRMASI (DİNAMİK JSON / CSV)
# =============================================================================
with tab_benchmark:
    bench = get_benchmark_summary()
    dl_m = bench["deeplab"]
    un_m = bench["unet_v2"]

    acc_diff = (dl_m["overall_accuracy"] - un_m["overall_accuracy"]) * 100.0
    miou_diff = (dl_m["mIoU"] - un_m["mIoU"]) * 100.0
    mdice_diff = (dl_m["mDice"] - un_m["mDice"]) * 100.0
    flood_diff = dl_m["flood_score"] - un_m["flood_score"]

    st.markdown(
        render_section_header(
            "Model Performans Karşılaştırması",
            f"FloodNet bağımsız test kümesi ({bench['num_test_images']} görüntü)",
        ),
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        | Metrik | U-Net v2 | DeepLabV3+ | Fark |
        | :--- | :---: | :---: | :---: |
        | **Pixel Accuracy** | %{un_m['overall_accuracy']*100:.2f} | **%{dl_m['overall_accuracy']*100:.2f}** | +{acc_diff:.2f}% |
        | **Mean IoU** | %{un_m['mIoU']*100:.2f} | **%{dl_m['mIoU']*100:.2f}** | **+{miou_diff:.2f}%** |
        | **Mean Dice** | %{un_m['mDice']*100:.2f} | **%{dl_m['mDice']*100:.2f}** | +{mdice_diff:.2f}% |
        | **Sel Etki Skoru** | {un_m['flood_score']:.4f} | **{dl_m['flood_score']:.4f}** | **+{flood_diff:.4f}** |
        """
    )

    st.markdown(
        f'<div class="info-callout">'
        f'<b>Sonuç:</b> Bağımsız test kümesindeki {bench["num_test_images"]} görüntü üzerinde DeepLabV3+, '
        f'dört temel metriğin tamamında U-Net v2 modelinden daha yüksek başarım göstermiştir. '
        f'Mean IoU (+{miou_diff:.2f} puan) ve Sel Etki Skoru (+{flood_diff:.4f}) artışı, DeepLabV3+ modelinin '
        f'su basmış yapı ve yolları daha yüksek doğrulukla ayırt ettiğini ortaya koymaktadır.'
        f'</div>',
        unsafe_allow_html=True,
    )

    fig_path = FIGURES_DIR / "regional_model_comparison.png"
    if fig_path.exists():
        st.markdown(render_section_header("Bölgesel Model Karşılaştırması"), unsafe_allow_html=True)
        st.image(str(fig_path), width="stretch")

    with st.expander("Teknik Ayrıntılar", expanded=False):
        import pandas as pd

        st.markdown("#### Bölgesel Izgara İstatistikleri (4×4, 8×8, 16×16 — Pearson, Spearman, Cohen's Kappa)")
        csv_path = bench["regional_csv_path"]
        if csv_path.exists():
            df_comp = pd.read_csv(csv_path)
            st.dataframe(df_comp, width="stretch", hide_index=True)

        sens = bench.get("sensitivity_analysis_8x8", {})
        if sens:
            st.markdown("#### Ağırlık Hassasiyet Analizi (8×8 Izgara)")
            sens_rows = []
            for profile_name, models_map in sens.items():
                for m_name, vals in models_map.items():
                    sens_rows.append(
                        {
                            "Profil": profile_name,
                            "Model": m_name,
                            "Impact Score MAE": vals.get("impact_score_mae"),
                            "Pearson r": vals.get("pearson_r"),
                            "Spearman rho": vals.get("spearman_rho"),
                            "Doğruluk (%)": vals.get("accuracy"),
                            "Macro F1 (%)": vals.get("macro_f1"),
                            "Cohen's Kappa": vals.get("cohens_kappa"),
                        }
                    )
            st.dataframe(pd.DataFrame(sens_rows), width="stretch", hide_index=True)

        st.markdown("#### Sınıf Bazlı IoU Ayrıntıları (10 Sınıf)")
        cls_rows = []
        for cls_key in dl_m["per_class_iou"]:
            u_val = un_m["per_class_iou"].get(cls_key, 0.0) * 100.0
            d_val = dl_m["per_class_iou"].get(cls_key, 0.0) * 100.0
            cls_rows.append(
                {
                    "Sınıf": cls_key,
                    "U-Net v2 IoU (%)": round(u_val, 2),
                    "DeepLabV3+ IoU (%)": round(d_val, 2),
                    "Fark (puan)": round(d_val - u_val, 2),
                }
            )
        cls_rows.append(
            {
                "Sınıf": "9 Sınıf Ortalama (Arka Plan Hariç)",
                "U-Net v2 IoU (%)": round(un_m["mIoU_9class"] * 100.0, 2),
                "DeepLabV3+ IoU (%)": round(dl_m["mIoU_9class"] * 100.0, 2),
                "Fark (puan)": round((dl_m["mIoU_9class"] - un_m["mIoU_9class"]) * 100.0, 2),
            }
        )
        st.dataframe(pd.DataFrame(cls_rows), width="stretch", hide_index=True)

# =============================================================================
# SEKME 3: YÖNTEM (KISA VE ANLAŞILIR ÖZET)
# =============================================================================
with tab_method:
    col_m1, col_m2 = st.columns(2, gap="large")

    with col_m1:
        st.markdown(
            """
            #### 3 Adımlı Analiz Akışı
            1. **Semantik Segmentasyon:** Hava görüntüsü `512×512` çözünürlükte 10 sınıfa (su basmış bina, su basmış yol, açık su ve diğer arazi sınıfları) ayrıştırılır.
            2. **Mekânsal Izgara Analizi:** Segmentasyon maskesi seçilen çözünürlükte (`4×4`, `8×8` veya `16×16`) eşit hücrelere bölünerek her hücredeki kritik sınıf oranları hesaplanır.
            3. **Önceliklendirme:** Hücreler bileşik Sel Etki Skoruna göre sıralanır ve Düşük / Orta / Yüksek risk sınıflarına ayrılır.

            #### Kullanılan Modeller
            - **DeepLabV3+:** ResNet-50 omurgası ve ASPP modülüyle yüksek doğruluk sunar (`40.35M` parametre, `%63.75` test mIoU).
            - **U-Net v2:** 4 seviyeli standart enkoder-dekoder yapısıyla kompakt ve hızlı çıkarım sağlar (`7.76M` parametre, `%44.65` test mIoU).
            """
        )

    with col_m2:
        st.markdown(
            """
            #### Sel Etki Skoru
            Her hücre için $0.0$–$1.0$ aralığında ağırlıklı bir etki skoru hesaplanır:

            $$\\text{Skor} = (w_{\\text{su}} \\cdot f_{\\text{su}}) + (w_{\\text{bina}} \\cdot f_{\\text{bina\\_baskını}}) + (w_{\\text{yol}} \\cdot f_{\\text{yol\\_baskını}})$$

            - Varsayılan ağırlıklar: Su `0.20`, Su Basmış Bina `0.45`, Su Basmış Yol `0.35`
            - Varsayılan risk eşikleri: **Düşük** `< 0.15`, **Orta** `0.15–0.40`, **Yüksek** `≥ 0.40`
            - Veri kaynağı: **FloodNet Supervised v1.0** (1.445 eğitim, 450 doğrulama, 448 bağımsız test görüntüsü)
            """
        )

    st.markdown(render_disclaimer_footer(), unsafe_allow_html=True)
