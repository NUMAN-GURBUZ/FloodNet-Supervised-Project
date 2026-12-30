"""Görselleştirme ve Şeffaf Kaplama Paketi — FloodNet."""
from __future__ import annotations

from src.visualization.overlay import (
    CATEGORY_COLORS,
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
    CLASS_LABELS_TR,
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

__all__ = [
    "CATEGORY_COLORS",
    "CLASS_LABELS_TR",
    "build_analysis_report_dict",
    "build_analysis_report_json",
    "build_analysis_report_markdown",
    "colorize_segmentation_mask",
    "create_delta_impact_overlay",
    "create_impact_overlay",
    "generate_diff_map",
    "get_studio_css",
    "get_top_critical_cells",
    "load_benchmark_data",
    "render_app_header",
    "render_cell_telemetry_card",
    "render_delta_legend",
    "render_disclaimer_footer",
    "render_risk_legend",
    "render_section_header",
    "render_segmentation_legend",
    "render_summary_metrics_bar",
    "sanitize_filename_part",
    "summarize_grid",
]
