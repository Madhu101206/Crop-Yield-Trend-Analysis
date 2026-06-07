"""
report_generator.py
====================
PDF report generator for the Crop Yield Trend Analysis Streamlit project.
Uses the fpdf2 library to produce a professionally styled, multi-section
PDF report covering dataset overview, top crops, regional productivity,
seasonal analysis, key insights, recommendations, and (optionally) ML
model performance metrics.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fpdf import FPDF

# ──────────────────────────────────────────────
# Colour palette (R, G, B)
# ──────────────────────────────────────────────
GREEN = (46, 125, 50)        # #2E7D32  – primary accent
LIGHT_GREEN = (232, 245, 233)  # #E8F5E9 – alternating row fill
WHITE = (255, 255, 255)


class CropAnalyticsReport(FPDF):
    """Custom FPDF subclass with branded header, footer, and helper methods
    for building a Crop Yield Trend Analysis report."""

    # ------------------------------------------------------------------ #
    # Header & Footer
    # ------------------------------------------------------------------ #
    def header(self) -> None:
        """Render a green banner with the report title on every page."""
        self.set_fill_color(*GREEN)
        self.rect(0, 0, self.w, 18, "F")  # full-width green bar
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*WHITE)
        self.set_y(4)
        self.cell(0, 10, "Crop Yield Trend Analysis Report", align="C")
        self.ln(18)  # push cursor below the header bar
        # Reset text colour for subsequent content
        self.set_text_color(0, 0, 0)

    def footer(self) -> None:
        """Render a simple page-number footer."""
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")

    # ------------------------------------------------------------------ #
    # Section helpers
    # ------------------------------------------------------------------ #
    def chapter_title(self, title: str) -> None:
        """Print a section title with a green underline."""
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(*GREEN)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        # Draw a green line beneath the title
        y = self.get_y()
        self.set_draw_color(*GREEN)
        self.set_line_width(0.6)
        self.line(self.l_margin, y, self.w - self.r_margin, y)
        self.ln(4)
        # Reset
        self.set_text_color(0, 0, 0)

    def chapter_body(self, text: str) -> None:
        """Print body text with comfortable spacing."""
        self.set_font("Helvetica", "", 11)
        self.set_text_color(50, 50, 50)
        self.multi_cell(0, 6, text)
        self.ln(3)
        self.set_text_color(0, 0, 0)

    # ------------------------------------------------------------------ #
    # Table helper
    # ------------------------------------------------------------------ #
    def add_table(
        self,
        headers: Sequence[str],
        data: Sequence[Sequence[str]],
        col_widths: Optional[Sequence[float]] = None,
    ) -> None:
        """Render a formatted table with alternating row colours.

        Parameters
        ----------
        headers : sequence of str
            Column header labels.
        data : sequence of sequences
            Row data – each inner sequence has the same length as *headers*.
        col_widths : sequence of float, optional
            Explicit column widths (in mm).  If *None*, columns share the
            available page width equally.
        """
        num_cols = len(headers)
        usable_width = self.w - self.l_margin - self.r_margin

        if col_widths is None:
            col_widths = [usable_width / num_cols] * num_cols

        row_height = 8

        # --- Header row ---------------------------------------------------
        self.set_font("Helvetica", "B", 10)
        self.set_fill_color(*GREEN)
        self.set_text_color(*WHITE)
        for i, header in enumerate(headers):
            self.cell(col_widths[i], row_height, str(header), border=1,
                      fill=True, align="C")
        self.ln(row_height)

        # --- Data rows -----------------------------------------------------
        self.set_font("Helvetica", "", 10)
        self.set_text_color(0, 0, 0)
        for row_idx, row in enumerate(data):
            # Alternate background: light green on even rows, white on odd
            if row_idx % 2 == 0:
                self.set_fill_color(*LIGHT_GREEN)
            else:
                self.set_fill_color(*WHITE)

            for col_idx, value in enumerate(row):
                self.cell(
                    col_widths[col_idx],
                    row_height,
                    str(value),
                    border=1,
                    fill=True,
                    align="C",
                )
            self.ln(row_height)

        self.ln(4)  # spacing after table


# ====================================================================== #
# Public API – report generation
# ====================================================================== #

def generate_pdf_report(summary_data: Dict[str, Any]) -> bytes:
    """Build a complete PDF report and return it as *bytes*.

    Parameters
    ----------
    summary_data : dict
        Expected keys (all optional – missing data is handled gracefully):

        * ``title`` – report title string
        * ``generated_at`` – human-readable timestamp
        * ``dataset_info`` – dict with ``num_rows``, ``num_cols``,
          ``crops_count``, ``regions_count``, …
        * ``top_crops`` – list of ``(crop_name, avg_yield)`` tuples
        * ``top_regions`` – list of ``(region_name, avg_yield)`` tuples
        * ``seasonal_summary`` – list of ``(season, avg_production)``
        * ``insights`` – list of insight strings
        * ``recommendations`` – list of recommendation strings
        * ``ml_metrics`` – dict with ``r2``, ``mae``, ``rmse`` (or *None*)

    Returns
    -------
    bytes
        The raw PDF content ready for download or streaming.
    """

    pdf = CropAnalyticsReport(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=20)

    # Safely extract data with defaults ----------------------------------
    title: str = summary_data.get("title", "Crop Yield Trend Analysis Report")
    generated_at: str = summary_data.get(
        "generated_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )
    dataset_info: Dict[str, Any] = summary_data.get("dataset_info", {})
    top_crops: List[Tuple[str, Any]] = summary_data.get("top_crops", [])
    top_regions: List[Tuple[str, Any]] = summary_data.get("top_regions", [])
    seasonal_summary: List[Tuple[str, Any]] = summary_data.get("seasonal_summary", [])
    insights: List[str] = summary_data.get("insights", [])
    recommendations: List[str] = summary_data.get("recommendations", [])
    ml_metrics: Optional[Dict[str, Any]] = summary_data.get("ml_metrics")

    # ── (a) Title Page ─────────────────────────────────────────────────
    pdf.add_page()
    pdf.ln(50)
    pdf.set_font("Helvetica", "B", 26)
    pdf.set_text_color(*GREEN)
    pdf.cell(0, 15, title, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, f"Generated on: {generated_at}", align="C",
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 11)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 10, "Generated by Crop Yield Trend Analysis System",
             align="C", new_x="LMARGIN", new_y="NEXT")

    # ── (b) Dataset Overview ───────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("Dataset Overview")

    if dataset_info:
        # Build a two-column summary table from whatever keys are present
        friendly_labels = {
            "num_rows": "Total Rows",
            "num_cols": "Total Columns",
            "crops_count": "Unique Crops",
            "regions_count": "Unique Regions",
            "seasons_count": "Seasons",
            "years_range": "Year Range",
            "min_year": "Min Year",
            "max_year": "Max Year",
        }
        table_data: List[Tuple[str, str]] = []
        for key, value in dataset_info.items():
            label = friendly_labels.get(key, key.replace("_", " ").title())
            table_data.append((label, str(value)))

        pdf.add_table(
            headers=["Metric", "Value"],
            data=table_data,
            col_widths=[95, 95],
        )
    else:
        pdf.chapter_body("No dataset information available.")

    # ── (c) Top Performing Crops ───────────────────────────────────────
    pdf.chapter_title("Top Performing Crops")
    if top_crops:
        formatted = [
            (str(crop), f"{float(yield_val):,.2f}")
            for crop, yield_val in top_crops
        ]
        pdf.add_table(
            headers=["Crop", "Average Yield"],
            data=formatted,
            col_widths=[95, 95],
        )
    else:
        pdf.chapter_body("No crop performance data available.")

    # ── (d) Regional Productivity ──────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("Regional Productivity")
    if top_regions:
        formatted = [
            (str(region), f"{float(yield_val):,.2f}")
            for region, yield_val in top_regions
        ]
        pdf.add_table(
            headers=["Region", "Average Yield"],
            data=formatted,
            col_widths=[95, 95],
        )
    else:
        pdf.chapter_body("No regional productivity data available.")

    # ── (e) Seasonal Analysis ──────────────────────────────────────────
    pdf.chapter_title("Seasonal Analysis")
    if seasonal_summary:
        formatted = [
            (str(season), f"{float(prod):,.2f}")
            for season, prod in seasonal_summary
        ]
        pdf.add_table(
            headers=["Season", "Average Production"],
            data=formatted,
            col_widths=[95, 95],
        )
    else:
        pdf.chapter_body("No seasonal analysis data available.")

    # ── (f) Key Insights ───────────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("Key Insights")
    if insights:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(50, 50, 50)
        for idx, insight in enumerate(insights, start=1):
            # Bullet prefix with a green bullet marker
            bullet_text = f"  \u2022  {insight}"
            # Check if we need a new page
            if pdf.get_y() > pdf.h - 30:
                pdf.add_page()
            pdf.multi_cell(0, 7, bullet_text)
            pdf.ln(2)
        pdf.set_text_color(0, 0, 0)
    else:
        pdf.chapter_body("No insights available.")

    # ── (g) Recommendations ────────────────────────────────────────────
    pdf.chapter_title("Recommendations")
    if recommendations:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(50, 50, 50)
        for idx, rec in enumerate(recommendations, start=1):
            bullet_text = f"  \u2022  {rec}"
            if pdf.get_y() > pdf.h - 30:
                pdf.add_page()
            pdf.multi_cell(0, 7, bullet_text)
            pdf.ln(2)
        pdf.set_text_color(0, 0, 0)
    else:
        pdf.chapter_body("No recommendations available.")

    # ── (h) ML Model Performance (optional) ────────────────────────────
    if ml_metrics:
        pdf.add_page()
        pdf.chapter_title("ML Model Performance")

        metrics_table: List[Tuple[str, str]] = []
        if ml_metrics.get("r2") is not None:
            metrics_table.append(("R\u00b2 Score", f"{float(ml_metrics['r2']):.4f}"))
        if ml_metrics.get("mae") is not None:
            metrics_table.append(
                ("Mean Absolute Error (MAE)", f"{float(ml_metrics['mae']):,.4f}")
            )
        if ml_metrics.get("rmse") is not None:
            metrics_table.append(
                ("Root Mean Squared Error (RMSE)", f"{float(ml_metrics['rmse']):,.4f}")
            )

        if metrics_table:
            pdf.add_table(
                headers=["Metric", "Value"],
                data=metrics_table,
                col_widths=[120, 70],
            )
        else:
            pdf.chapter_body("ML metrics were provided but contained no values.")

    # ── Output as bytes ────────────────────────────────────────────────
    return bytes(pdf.output())
