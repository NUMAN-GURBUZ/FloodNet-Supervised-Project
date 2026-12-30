"""FloodNet Sel Sonrası Hava Görüntüsü Analizi ve Bölgesel Karar Destek Sistemi.

Bu yazılım; sel afeti sonrasında insansız hava araçları (İHA) ve keşif uçakları tarafından
çekilen hava fotoğraflarını derin öğrenme modelleri ile analiz ederek su taşkınlarını, su altında
kalan yapıları ve kapanan ulaşım yollarını tespit etmek amacıyla geliştirilmiştir.

Modeller: U-Net v2 (ResNet-34) ve DeepLabV3+ (ResNet-50 ASPP).
Veri Tabanı: FloodNet Supervised v1.0 (10 Semantik Sınıf).
"""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

from src.analysis.grid import GridAnalyzer, GridAnalysisResult
from src.analysis.impact_scorer import (
    ImpactCategory,
    ImpactScorer,
    ImpactThresholds,
    ImpactWeights,
)
from src.config import FIGURES_DIR, REPORTS_DIR
from src.data.classes import VIS_PALETTE, class_name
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
    render_cell_telemetry_card,
)

# -----------------------------------------------------------------------------
# 1. Sayfa Yapılandırması ve Kurumsal Stil
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="FloodNet Sel Analiz ve Bölgesel Karar Destek Sistemi",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_studio_css(), unsafe_allow_html=True)


@st.cache_resource
def load_inference_engine() -> FloodNetInferenceEngine:
    """Derin öğrenme çıkarım motorunu belleğe yükler ve oturum boyunca önbellekte tutar."""
    return get_inference_engine()


engine = load_inference_engine()
device_label = "NVIDIA CUDA Donanım Hızlandırma" if engine.device.type == "cuda" else "CPU Standart İşlemci"

# -----------------------------------------------------------------------------
# 2. Kurumsal Üst Başlık Paneli
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="studio-header">
        <div>
            <div class="studio-title">
                FLOODNET — Sel Sonrası Hava Görüntüsü Analizi ve Bölgesel Risk Değerlendirme Sistemi
            </div>
            <div class="studio-tagline">
                Hava Fotoğrafları Üzerinde 10 Sınıflı Semantik Segmentasyon ve Mekânsal Afet Önceliklendirme Modeli
            </div>
        </div>
        <div>
            <span class="status-badge">SİSTEM DURUMU: {device_label}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# 3. Sol Parametre Paneli (Sidebar)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Analiz ve Hesaplama Parametreleri")
    st.markdown(
        "<div style='font-size:0.83rem; color:#94A3B8; margin-bottom:12px; line-height:1.4;'>"
        "Bu paneldeki ayarlar; görüntünün mekânsal ızgara çözünürlüğünü, risk skorlama ağırlıklarını "
        "ve harita görselleştirme katmanlarını belirler.</div>",
        unsafe_allow_html=True,
    )

    # 1. Mekânsal Çözünürlük (Grid)
    st.markdown("#### 1. Mekânsal Bölümleme Çözünürlüğü")
    grid_choice = st.selectbox(
        "Izgara Boyutu (Hücre Sayısı):",
        options=[4, 8, 16],
        index=1,
        format_func=lambda x: f"{x}x{x} Bölümleme ({x*x} Hücre)",
        help=(
            "4x4: Geniş mahalle/bölge ölçeği (16 büyük hücre)\n"
            "8x8: Standart operasyonel ölçek (64 hücre, önerilen denge)\n"
            "16x16: Sokak ve münferit yapı öbeği ölçeği (256 detaylı hücre)"
        ),
    )
    st.markdown(
        f"<div style='font-size:0.78rem; color:#64748B; margin-top:-6px; margin-bottom:12px;'>"
        f"Seçilen: 512x512 piksel görüntü her biri {512//grid_choice}x{512//grid_choice} piksellik {grid_choice*grid_choice} eşit alana bölünür.</div>",
        unsafe_allow_html=True,
    )

    # 2. Önceliklendirme Ağırlık Profili
    st.markdown("#### 2. Afet Değerlendirme Öncelik Profili")
    weight_profile_name = st.selectbox(
        "Operasyonel Ağırlık Dağılımı:",
        options=[
            "Can Güvenliği ve Arama-Kurtarma Önceliği (Standart)",
            "Lojistik Ulaşım ve Tahliye Koridoru Önceliği",
            "Eşit Ağırlıklı Afet Dağılımı (Nötr)",
            "Bina Baskınlığı Odaklı Yapısal Risk",
            "Özel Ağırlık Belirleme",
        ],
        index=0,
        help="Her bileşenin (Su Kütlesi, Su Basmış Bina, Su Basmış Yol) Sel Etki Skoruna katkısını belirler.",
    )

    if weight_profile_name == "Can Güvenliği ve Arama-Kurtarma Önceliği (Standart)":
        weights = ImpactWeights(w_water=0.20, w_bld_flood=0.45, w_road_flood=0.35)
        st.markdown(
            "<div style='font-size:0.78rem; color:#94A3B8; margin-top:-6px; margin-bottom:12px;'>"
            "Ağırlıklar: Bina: 0.45 | Yol: 0.35 | Su: 0.20 (Binalarda mahsur kalan canlıların kurtarılmasına öncelik verir).</div>",
            unsafe_allow_html=True,
        )
    elif weight_profile_name == "Lojistik Ulaşım ve Tahliye Koridoru Önceliği":
        weights = ImpactWeights(w_water=0.15, w_bld_flood=0.35, w_road_flood=0.50)
        st.markdown(
            "<div style='font-size:0.78rem; color:#94A3B8; margin-top:-6px; margin-bottom:12px;'>"
            "Ağırlıklar: Yol: 0.50 | Bina: 0.35 | Su: 0.15 (Tahliye güzergahlarının ve yolların açık kalmasına odaklanır).</div>",
            unsafe_allow_html=True,
        )
    elif weight_profile_name == "Eşit Ağırlıklı Afet Dağılımı (Nötr)":
        weights = ImpactWeights(w_water=0.333, w_bld_flood=0.333, w_road_flood=0.334)
        st.markdown(
            "<div style='font-size:0.78rem; color:#94A3B8; margin-top:-6px; margin-bottom:12px;'>"
            "Ağırlıklar: Eşit üçte bir (Her unsura nesnel eşit ağırlık verir).</div>",
            unsafe_allow_html=True,
        )
    elif weight_profile_name == "Bina Baskınlığı Odaklı Yapısal Risk":
        weights = ImpactWeights(w_water=0.10, w_bld_flood=0.60, w_road_flood=0.30)
        st.markdown(
            "<div style='font-size:0.78rem; color:#94A3B8; margin-top:-6px; margin-bottom:12px;'>"
            "Ağırlıklar: Bina: 0.60 | Yol: 0.30 | Su: 0.10 (Bina hasarlarına maksimum hassasiyet sağlar).</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown("<div style='font-size:0.8rem; color:#CBD5E1;'>Ağırlık toplamı tam olarak 1.0 olmalıdır:</div>", unsafe_allow_html=True)
        w_bld = st.slider("Bina Baskını Ağırlığı (w_bina):", 0.0, 1.0, 0.45, 0.05)
        w_road = st.slider("Yol Baskını Ağırlığı (w_yol):", 0.0, 1.0, 0.35, 0.05)
        w_wat = max(0.0, round(1.0 - (w_bld + w_road), 4))
        st.markdown(f"<div style='font-size:0.8rem; color:#38BDF8;'>Hesaplanan Su Ağırlığı (w_su): <b>{w_wat:.2f}</b></div>", unsafe_allow_html=True)
        try:
            weights = ImpactWeights(w_water=w_wat, w_bld_flood=w_bld, w_road_flood=w_road)
        except ValueError as err:
            st.error(str(err))
            weights = ImpactWeights()

    # 3. Risk Sınıflandırma Eşikleri
    st.markdown("#### 3. Risk Kategorisi Eşikleri")
    col_t1, col_t2 = st.columns(2)
    with col_t1:
        low_t = st.number_input("Düşük/Orta Sınırı:", min_value=0.05, max_value=0.30, value=0.15, step=0.05)
    with col_t2:
        high_t = st.number_input("Orta/Yüksek Sınırı:", min_value=0.30, max_value=0.70, value=0.40, step=0.05)

    thresholds = ImpactThresholds(low_threshold=low_t, high_threshold=high_t)
    st.markdown(
        f"<div style='font-size:0.75rem; color:#64748B; margin-top:-6px; margin-bottom:12px;'>"
        f"Yeşil: &lt;{low_t:.2f} | Turuncu: {low_t:.2f}–{high_t:.2f} | Kırmızı: &ge;{high_t:.2f}</div>",
        unsafe_allow_html=True,
    )

    # 4. Görselleştirme Ayarları
    st.markdown("#### 4. Harita Katman Kontrolleri")
    overlay_alpha = st.slider("Isı Haritası Saydamlığı:", 0.1, 0.9, 0.45, 0.05, help="Orijinal zemin fotoğrafı ile risk renkleri arasındaki geçiş şeffaflığı.")
    show_grid_lines = st.checkbox("Izgara Sınır Çizgilerini Çiz", value=True)
    show_cell_labels = st.checkbox("Hücre Üzerine Sayısal Skoru Yaz", value=True)

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.75rem; color:#64748B; text-align:center;'>"
        "FloodNet Araştırma ve Geliştirme Projesi<br>Tüm Modeller Salt-Okunur Doğrulanmıştır</div>",
        unsafe_allow_html=True,
    )

# -----------------------------------------------------------------------------
# 4. Ana Çalışma Sekmeleri (Üst Navigasyon)
# -----------------------------------------------------------------------------
tab_studio, tab_benchmark, tab_methodology = st.tabs(
    [
        "Afet Analiz İstasyonu",
        "Bilimsel Doğrulama ve Benchmark Laboratuvarı",
        "Metodoloji ve Sistem Rehberi",
    ]
)

# =============================================================================
# BÖLÜM 1: AFET ANALİZ İSTASYONU
# =============================================================================
with tab_studio:
    # 1. Girdi ve Model Seçim Şeridi
    col_in1, col_in2, col_in3 = st.columns([2, 1, 1])

    with col_in1:
        img_source_type = st.radio(
            "Analiz Edilecek Görüntü Kaynağı:",
            ["FloodNet Resmi Test Kümesinden Seç", "Kendi Hava Fotoğrafınızı Yükleyin (JPG/PNG)"],
            horizontal=True,
        )

    with col_in2:
        model_choice = st.selectbox(
            "Kullanılacak Segmentasyon Modeli:",
            [
                "DeepLabV3+ (ResNet-50 ASPP — Yüksek Doğruluk)",
                "U-Net v2 (ResNet-34 — Hızlı Çıkarım)",
                "Çift Model Karşılaştırma Modu",
            ],
            index=0,
            help="DeepLabV3+ genişletilmiş konvolüsyon modülü (ASPP) sayesinde doğrusal yolları daha kesintisiz yakalar. U-Net v2 daha kompakt ve hızlıdır.",
        )

    with col_in3:
        view_mode = st.selectbox(
            "Sağ Panel Görünüm Katmanı:",
            [
                "Bölgesel Sel Etki Haritası",
                "10 Sınıflı Semantik Segmentasyon Maskesi",
                "Model Fark Haritası (|Δ Score|)",
            ],
            index=0,
            help="İncelemek istediğiniz mekânsal çıktı katmanını seçin.",
        )

    # 2. Görüntü Dosyasını Yükleme
    image_loaded = False
    sample_name = "Bilinmeyen"
    img_rgb: np.ndarray | None = None
    gt_mask: np.ndarray | None = None
    is_official_test = False

    if img_source_type == "FloodNet Resmi Test Kümesinden Seç":
        sample_list = engine.list_test_samples()
        if not sample_list:
            st.error("Test görüntüsü dizini bulunamadı!")
        else:
            def format_stem_label(stem: str) -> str:
                tag_map = {
                    "10163": "Örnek 10163 — Ağır Kentsel Su Baskını ve Yol Çökmesi",
                    "10164": "Örnek 10164 — Yerleşim Alanı ve Mahsur Kalan Binalar",
                    "10174": "Örnek 10174 — Geniş Su Kütlesi ve Ağaçlık Koridor",
                    "10188": "Örnek 10188 — Kısmi Su Birikintisi ve Araç Yoğunluğu",
                    "10235": "Örnek 10235 — Kırsal Ulaşım Yolu ve Çevre Taşkını",
                    "10320": "Örnek 10320 — Karma Kentsel ve Altyapı Hasarı",
                }
                return tag_map.get(stem, f"Görüntü No: {stem}")

            popular_stems = ["10163", "10164", "10174", "10188", "10235", "10320"]
            default_idx = 0
            for fav in popular_stems:
                if fav in sample_list:
                    default_idx = sample_list.index(fav)
                    break

            selected_stem = st.selectbox(
                "İncelenecek Hava Fotoğrafı:",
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
            "Bilgisayarınızdan Hava Fotoğrafı Seçin:",
            type=["jpg", "jpeg", "png"],
            help="Sistem görüntüyü otomatik olarak modele uygun biçimde 512x512 piksel çözünürlüğe ölçekleyecektir.",
        )
        if uploaded_file is not None:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Yüklenen dosya geçerli bir görüntü olarak okunamadı. Lütfen başka bir JPG/PNG dosyası deneyin.")
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                sample_name = uploaded_file.name
                gt_mask = None
                is_official_test = False
                image_loaded = True
        else:
            st.info("Lütfen bilgisayarınızdan bir hava fotoğrafı yükleyin veya yukarıdan 'FloodNet Resmi Test Kümesinden Seç' seçeneğini işaretleyin.")

    # 3. Model Tahmini ve Izgara Analizi
    if image_loaded and img_rgb is not None:
        if "selected_cell_coord" not in st.session_state:
            st.session_state.selected_cell_coord = (0, 0)

        with st.spinner("Model çalıştırılıyor ve mekânsal sel etki skorları hesaplanıyor..."):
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

        # 4. Seçili Görünüme Göre Sağ Tuvali Oluşturma
        hl_coord = st.session_state.selected_cell_coord

        if view_mode == "Bölgesel Sel Etki Haritası":
            right_canvas_img = create_impact_overlay(
                img_rgb,
                active_grid,
                alpha=overlay_alpha,
                show_grid=show_grid_lines,
                show_labels=show_cell_labels,
                highlight_cell=hl_coord,
            )
            right_title = f"Bölgesel Sel Etki Haritası ({grid_choice}x{grid_choice} Izgara)"
            right_caption = f"Seçili İnceleme Hücresi: [{hl_coord[0]}, {hl_coord[1]}] (Mavi-Beyaz Çerçeve ile Vurgulanmıştır)"

        elif view_mode == "10 Sınıflı Semantik Segmentasyon Maskesi":
            right_canvas_img = colorize_segmentation_mask(active_pred)
            right_title = "Piksel Düzeyinde 10 Sınıflı Semantik Segmentasyon"
            right_caption = f"Model Tahmin Çıktısı ({model_choice.split()[0]})"

        else:  # Model Fark Haritası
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
            right_title = "Modeller Arası Bölgesel Fark Haritası (|Δ Score|)"
            right_caption = "Mavi: İki modelin mutabık olduğu alanlar | Kırmızı/Sarı: Modellerin etki skoru bakımından ayrıştığı bölgeler"

        # 5. İki Geniş Odak Paneli
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("#### Orijinal Hava Fotoğrafı")
            st.image(img_rgb, caption=f"Dosya: {sample_name} | Çözünürlük: 512x512 Piksel", width="stretch")

        with col_c2:
            st.markdown(f"#### {right_title}")
            st.image(right_canvas_img, caption=right_caption, width="stretch")

        # Renk Açıklama Lejantı
        st.markdown(
            """
            <div style="display: flex; gap: 24px; justify-content: center; margin: 10px 0 16px 0; background-color: #1E293B; padding: 10px 18px; border-radius: 6px; border: 1px solid #334155;">
                <div style="display:flex; align-items:center;">
                    <span style="display:inline-block; width:14px; height:14px; background-color:#2ECC71; border-radius:3px; margin-right:8px;"></span>
                    <span style="font-size:0.85rem; color:#F1F5F9;"><b>Düşük Risk (&lt; 0.15):</b> Taşkın etkisi minimal, yapılar ve yollar genel olarak kuru</span>
                </div>
                <div style="display:flex; align-items:center;">
                    <span style="display:inline-block; width:14px; height:14px; background-color:#E67E22; border-radius:3px; margin-right:8px;"></span>
                    <span style="font-size:0.85rem; color:#F1F5F9;"><b>Orta Risk (0.15 - 0.40):</b> Kısmi su birikintisi ve su teması, dikkatli geçiş bölgesi</span>
                </div>
                <div style="display:flex; align-items:center;">
                    <span style="display:inline-block; width:14px; height:14px; background-color:#E74C3C; border-radius:3px; margin-right:8px;"></span>
                    <span style="font-size:0.85rem; color:#F1F5F9;"><b>Yüksek Risk (&ge; 0.40):</b> Kritik su baskını; binalar ve yollar su altında, öncelikli müdahale</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 6. Öncelikli Hücre İnceleme Bölümü
        top_cells = get_top_critical_cells(active_grid, top_k=5)

        st.markdown("### Öncelikli İnceleme Gerektiren Bölgeler")
        st.markdown(
            "<div style='font-size:0.88rem; color:#94A3B8; margin-bottom:12px; line-height:1.5;'>"
            "Bu liste; seçilen ağırlık profili doğrultusunda hava fotoğrafında en yüksek sel etki skorunun "
            "ölçüldüğü ilk 5 hücreyi göstermektedir. Bir butona tıklayarak ilgili hücrenin haritada mavi-beyaz çerçeveyle "
            "vurgulanmasını sağlayabilir ve ayrıntılı dökümünü inceleyebilirsiniz.</div>",
            unsafe_allow_html=True,
        )

        if top_cells:
            cols_top = st.columns(len(top_cells))
            for idx, c in enumerate(top_cells):
                with cols_top[idx]:
                    cat_turkish = {"High": "Yüksek Risk", "Medium": "Orta Risk", "Low": "Düşük Risk"}.get(c.impact_category or "Low", "Normal")
                    btn_label = f"Hücre [{c.row}, {c.col}]\nSkor: {c.impact_score:.3f} ({cat_turkish})"
                    if st.button(
                        btn_label,
                        key=f"btn_cell_{c.row}_{c.col}",
                        width="stretch",
                    ):
                        st.session_state.selected_cell_coord = (c.row, c.col)
                        st.rerun()

        # Doğrudan Hücre Seçici (Kullanıcı istediği herhangi bir hücreyi de seçebilsin)
        with st.expander("Tüm Hücreler Arasından Manuel Seçim Yap", expanded=False):
            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                man_row = st.selectbox("Satır İndeksi:", list(range(grid_choice)), index=min(hl_coord[0], grid_choice - 1))
            with col_sel2:
                man_col = st.selectbox("Sütun İndeksi:", list(range(grid_choice)), index=min(hl_coord[1], grid_choice - 1))
            if (man_row, man_col) != hl_coord:
                st.session_state.selected_cell_coord = (man_row, man_col)
                st.rerun()

        # 7. Seçili Hücre Telemetri Kartı
        sel_r, sel_c = st.session_state.selected_cell_coord
        sel_r = min(sel_r, grid_choice - 1)
        sel_c = min(sel_c, grid_choice - 1)
        active_cell = active_grid.get_cell(sel_r, sel_c)

        st.markdown(render_cell_telemetry_card(active_cell), unsafe_allow_html=True)

        # 8. Bilimsel ve Operasyonel Sorumluluk Beyanı
        st.markdown(
            """
            <div class="warning-callout">
                <b>ÖNEMLİ METODOLOJİK VE YASAL AÇIKLAMA:</b><br>
                Bu sistem hava fotoğraflarındaki su piksellerinin kaplama alanına dayalı <b>göreli bir uzamsal karar destek modelidir</b>.
                Görüntülenen ızgara hücreleri gerçek dünya coğrafi koordinatlarını, kadastro parsellerini veya belediye sınırlarını temsil etmez.<br>
                Hesaplanan Sel Etki Skoru; binaların statik çökme riskini, can kaybı durumunu, suyun fiziksel derinliğini (santimetre cinsinden)
                veya yolların taşıt geçişine uygunluğunu garanti etmez. Sahadaki resmi müdahale birimlerinin değerlendirmesi esastır.
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 9. Zemin Gerçeği (Ground Truth) Doğrulama Paneli
        if is_official_test and gt_mask is not None:
            with st.expander("Zemin Gerçeği (Ground Truth) ile Model Karşılaştırma ve Hata Haritası", expanded=False):
                st.markdown(
                    "<div style='font-size:0.88rem; color:#94A3B8; margin-bottom:14px; line-height:1.5;'>"
                    "Resmi FloodNet veri kümesindeki insan eliyle etiketlenmiş gerçek zemin maskesi ile modelin "
                    "ürettiği tahmin maskesi piksel piksel karşılaştırılmaktadır. Gri alanlar doğru tahmin edilen, "
                    "kırmızı alanlar ise modelin yanıldığı pikselleri gösterir.</div>",
                    unsafe_allow_html=True,
                )
                col_g1, col_g2, col_g3 = st.columns(3)
                with col_g1:
                    st.subheader("Gerçek Zemin Etiketi (Ground Truth)")
                    gt_col = colorize_segmentation_mask(gt_mask)
                    st.image(gt_col, caption="Resmi İnsan Etiketli Maske", width="stretch")
                with col_g2:
                    st.subheader("Piksel Hata Dağılımı")
                    diff_m = generate_diff_map(active_pred, gt_mask)
                    st.image(diff_m, caption="Gri: Doğru Piksel | Kırmızı: Hatalı Piksel", width="stretch")
                with col_g3:
                    st.subheader("Bu Görüntünün Doğruluk Metrikleri")
                    single_acc = float((active_pred == gt_mask).mean() * 100)
                    st.metric("Görüntü Piksel Doğruluğu (Accuracy)", f"%{single_acc:.2f}")

                    water_inter = int(((active_pred == 5) & (gt_mask == 5)).sum())
                    water_union = int(((active_pred == 5) | (gt_mask == 5)).sum())
                    w_iou = f"%{water_inter / water_union * 100:.1f}" if water_union > 0 else "Görüntüde Mevcut Değil"
                    st.metric("Su Kütlesi IoU (Bu Görüntü)", w_iou)

                    bld_inter = int(((active_pred == 1) & (gt_mask == 1)).sum())
                    bld_union = int(((active_pred == 1) | (gt_mask == 1)).sum())
                    b_iou = f"%{bld_inter / bld_union * 100:.1f}" if bld_union > 0 else "Görüntüde Mevcut Değil"
                    st.metric("Su Basmış Bina IoU (Bu Görüntü)", b_iou)

        else:
            st.markdown(
                """
                <div class="info-callout">
                    <b>BİLGİLENDİRME:</b> Harici olarak yüklenen kullanıcı fotoğraflarında önceden hazırlanmış bir
                    <b>Zemin Gerçeği (Ground Truth)</b> etiketi bulunmamaktadır. Bu nedenle model doğrudan çıkarım
                    modunda çalışmakta, yanıltıcı olmaması adına doğruluk metrikleri ve hata haritaları gizlenmektedir.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 10. Bağlamsal Durum Raporu İndirme
        st.markdown("### Analiz Raporu İndirme")
        st.markdown(
            "<div style='font-size:0.85rem; color:#94A3B8; margin-bottom:12px;'>"
            "Bu analizde hesaplanan tüm hücre koordinatlarını, sınıf oranlarını ve özet etki değerlerini "
            "sahadaki koordinasyon birimlerine iletmek üzere yapılandırılmış formatlarda indirebilirsiniz.</div>",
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
                label="JSON Formatında Veri İndir",
                data=json_output,
                file_name=f"flood_report_{sample_name}_{rep_model_name}.json",
                mime="application/json",
                width="stretch",
            )
        with col_d2:
            st.download_button(
                label="Markdown Formatında Durum Raporu İndir",
                data=md_output,
                file_name=f"flood_report_{sample_name}_{rep_model_name}.md",
                mime="text/markdown",
                width="stretch",
            )

# =============================================================================
# BÖLÜM 2: BİLİMSEL DOĞRULAMA VE BENCHMARK LABORATUVARI
# =============================================================================
with tab_benchmark:
    st.markdown("### Küresel Model Doğrulama ve Akademik Benchmark Laboratuvarı")
    st.markdown(
        """
        <div class="info-callout">
            <b>ÖNEMLİ METODOLOJİK BİLGİLENDİRME:</b><br>
            Bu laboratuvar panelinde sunulan değerler tek bir hava fotoğrafının skoru değildir.
            FloodNet Supervised v1.0 veri tabanının eğitim sürecinde modele hiç gösterilmemiş
            <b>bağımsız test kümesindeki 448 görüntünün tamamı (28,672 bölgesel hücre)</b> üzerinden
            ölçülmüş, akademik ve istatistiksel olarak doğrulanmış küresel test sonuçlarıdır.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("DeepLabV3+ mIoU", "%63.75", delta="+19.10% (U-Net'e Göre Üstün)")
    col_m2.metric("U-Net v2 mIoU", "%44.65", delta="Kompakt Model (7.76M Parametre)")
    col_m3.metric("Spearman Sıra Korelasyonu", "0.8744", delta="DeepLabV3+ (Güçlü Sıralama)")
    col_m4.metric("Cohen's Kappa Tutarlılığı", "0.8015", delta="Neredeyse Mükemmel Uyum")

    tab_b1, tab_b2 = st.tabs(["Piksel Düzeyinde Segmentasyon Metrikleri", "Bölgesel Izgara Doğrulaması (4x4, 8x8, 16x16)"])

    with tab_b1:
        st.subheader("448 Bağımsız Test Görüntüsü Üzerinde Sınıf Bazlı Doğruluk")
        st.markdown(
            """
            | Metrik / Değerlendirilen Sınıf | U-Net v2 (Kompakt) | DeepLabV3+ (Nihai) | Başarım Farkı | Metriğin Açıklaması ve Sahadaki Anlamı |
            | :--- | :---: | :---: | :---: | :--- |
            | **Genel Piksel Doğruluğu (Overall Accuracy)** | %76.12 | **%86.91** | +10.79% | Doğru sınıflandırılan piksellerin toplam piksel sayısına oranı |
            | **Ortalama IoU (10 Sınıf - Muhafazakar)** | %44.65 | **%63.75** | **+19.10%** | Belirsiz Arka Plan dahil 10 sınıfın ortalama kesişim/birleşim başarımı |
            | **Ortalama IoU (9 Sınıf - Arka Plan Hariç)** | %49.61 | **%69.15** | +19.54% | Yalnızca tanımlı 9 afet sınıfı dikkate alındığındaki net başarım |
            | **Ortalama Dice / F1 Katsayısı** | %58.96 | **%75.86** | +16.90% | Hassasiyet (Precision) ve duyarlılığın (Recall) harmonik ortalaması |
            | **Su Basmış Bina IoU (Building-Flooded)** | %61.23 | **%68.69** | +7.46% | Su altında kalan yapıları doğru sınırlandırma oranı |
            | **Su Basmış Yol IoU (Road-Flooded — Kritik)** | %32.56 | **%53.06** | **+20.50%** | Kesintisiz doğrusal ulaşım hatlarını su altında tespit etme başarısı |
            | **Açık Su Kütlesi IoU (Water)** | %51.82 | **%66.91** | +15.09% | Nehir, gölet ve taşkın su kütlelerini doğru ayırt etme oranı |
            """
        )

        st.markdown(
            "<div style='font-size:0.85rem; color:#94A3B8; margin-top:14px; line-height:1.5;'>"
            "<b>Teknik Çıkarım:</b> DeepLabV3+ mimarisi, sahip olduğu Atrous Spatial Pyramid Pooling (ASPP) katmanı sayesinde "
            "farklı ölçeklerdeki geniş bağlamsal bilgiyi yakalamaktadır. Bu durum özellikle ince, uzun ve doğrusal "
            "su basmış yolların tespitinde U-Net'e göre <b>+20.50 puanlık (%63 bağıl) devasa bir üstünlük</b> sağlamaktadır.</div>",
            unsafe_allow_html=True,
        )

    with tab_b2:
        st.subheader("Bölgesel Önceliklendirme Doğruluğu (Ground Truth ile Hücre Bazlı Uyum)")
        st.markdown(
            "<div style='font-size:0.85rem; color:#94A3B8; margin-bottom:12px; line-height:1.5;'>"
            "Modellerin tahmin ettiği bölgesel su, bina ve yol oranları, gerçek zemin etiketlerinden (Ground Truth) "
            "hesaplanan oranlarla 3 farklı mekânsal çözünürlükte karşılaştırılmıştır.</div>",
            unsafe_allow_html=True,
        )

        csv_path = REPORTS_DIR / "stage5_model_comparison.csv"
        if csv_path.exists():
            import pandas as pd
            df_comp = pd.read_csv(csv_path)
            st.dataframe(df_comp, width="stretch")

        fig_path = FIGURES_DIR / "regional_model_comparison.png"
        if fig_path.exists():
            st.image(str(fig_path), caption="Bölgesel Model Karşılaştırma Grafikleri (Hata Çubukları, Kappa ve Sıra Korelasyonları)", width="stretch")

# =============================================================================
# BÖLÜM 3: METODOLOJİ VE SİSTEM REHBERİ
# =============================================================================
with tab_methodology:
    st.markdown("### Metodoloji, Model Mimarileri ve Hesaplama Rehberi")

    col_r1, col_r2 = st.columns(2)

    with col_r1:
        st.markdown(
            """
            #### 1. Projenin Amacı ve Operasyonel Kapsamı
            Bu proje; kasırga, fırtına kabarması ve nehir taşkınları gibi büyük afetlerin ardından arama-kurtarma,
            tahliye ve acil lojistik ekiplerinin sahadaki kritik bölgeleri hızlıca tespit edebilmesi için geliştirilmiştir.

            #### 2. FloodNet Veri Kümesi ve 10 Semantik Sınıf
            Model eğitimi ve testi için uluslararası FloodNet Supervised v1.0 veri tabanı kullanılmıştır:
            - **0. Arka Plan (Background):** Tanımsız veya sınıflandırılmamış alanlar
            - **1. Su Basmış Bina (Building-Flooded):** Temeli veya çevresi suyla temas halinde olan yapılar
            - **2. Kuru Bina (Building-Non-Flooded):** Su baskınından etkilenmemiş kuru yapılar
            - **3. Su Basmış Yol (Road-Flooded):** Taşıt geçişini engelleyen su altında kalmış ulaşım yolları
            - **4. Kuru Yol (Road-Non-Flooded):** Açık ve güvenli ulaşım yolları
            - **5. Açık Su (Water):** Nehir, göl, drenaj kanalı veya geniş su kütleleri
            - **6. Ağaç (Tree):** Ağaçlık alanlar ve bitki örtüsü
            - **7. Araç (Vehicle):** Otomobil, kamyonet ve diğer motorlu taşıtlar
            - **8. Havuz (Pool):** Yüzme havuzları
            - **9. Çim / Toprak (Grass):** Çimenlik, çayır ve açık toprak araziler

            #### 3. Derin Öğrenme Modelleri
            - **U-Net v2:** ResNet-34 omurgası üzerinde inşa edilmiş atlama bağlantılı (skip-connection) konvolüsyonel enkoder-dekoder ağı. Toplam 7.76 milyon parametreye sahiptir ve GPU üzerinde görüntü başına ortalama 11 milisaniyede çıkarım yapar.
            - **DeepLabV3+:** ResNet-50 omurgası, Atrous Spatial Pyramid Pooling (ASPP) ve düşük seviyeli özellik füzyonu kullanan gelişmiş segmentasyon ağı. Toplam 40.35 milyon parametreye sahiptir ve görüntü başına 14 milisaniyede çıkarım yapar.
            """
        )

    with col_r2:
        st.markdown(
            """
            #### 4. Sel Etki Skoru (Impact Score) Formülasyonu
            Görüntü üzerindeki segmentasyon maskesi düzenli mekânsal hücrelere bölünür. Her hücre içindeki pikseller
            sayılarak ilgili sınıfların hücre alanına oranı hesaplanır:

            $$\\text{Sel Etki Skoru} = (w_{\\text{su}} \\cdot f_{\\text{su}}) + (w_{\\text{bina}} \\cdot f_{\\text{bina\\_baskını}}) + (w_{\\text{yol}} \\cdot f_{\\text{yol\\_baskını}})$$

            Burada:
            - $f_{\\text{su}}$: Hücredeki açık su piksellerinin oranı ($0.0 - 1.0$)
            - $f_{\\text{bina\\_baskını}}$: Hücredeki su basmış bina piksellerinin oranı ($0.0 - 1.0$)
            - $f_{\\text{yol\\_baskını}}$: Hücredeki su basmış yol piksellerinin oranı ($0.0 - 1.0$)
            - Katsayılar toplamı: $w_{\\text{su}} + w_{\\text{bina}} + w_{\\text{yol}} = 1.0$ (Standart profil: $0.20, 0.45, 0.35$)

            #### 5. Ağırlıkların Gerekçelendirilmesi
            - **Bina Baskını (0.45):** Can güvenliğini ve mahsur kalma tehlikesini temsil ettiği için en yüksek ağırlığa sahiptir.
            - **Yol Baskını (0.35):** Tahliye koridorlarının kapanmasını ve ambulans/itfaiye ulaşımını doğrudan etkilediği için ikinci önceliktir.
            - **Su Kütlesi (0.20):** Genel taşkın havzasını ve drenaj yayılımını gösterdiği için temel zemin ağırlığı olarak eklenir.

            #### 6. Risk Seviyesi Eşikleri
            - **Düşük Etki (Yeşil):** $\\text{Skor} < 0.15$
            - **Orta Düzey Etki (Turuncu):** $0.15 \\le \\text{Skor} < 0.40$
            - **Yüksek Etki (Kırmızı):** $\\text{Skor} \\ge 0.40$ (Öncelikli müdahale gereksinimi)
            """
        )
