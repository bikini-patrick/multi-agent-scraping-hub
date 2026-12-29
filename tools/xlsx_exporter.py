"""Zero-dependency OpenXML (.xlsx) procurement price comparison report exporter.

Generates a multi-sheet styled Excel workbook using only Python's standard library:
- Sheet 1 (`采购核价汇总`): Executive BOM summary with live Excel cost formulas (`ROUND(E*G,2)`, `SUM(...)`),
  frozen header row, auto-filter, currency/percentage formatting, and round-trip BOM re-import compatibility.
- Sheet 2 (`全渠道比价明细`): Ranked multi-channel verified offers with lowest-price / MOQ-warning highlights
  and clickable external hyperlinks.
"""

from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from typing import Any
from xml.sax.saxutils import escape as xml_escape

ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
FORMULA_INJECTION_RE = re.compile(r"^[\s]*([=+@]|-[A-Za-z@(])")

# Style indices (cellXfs in xl/styles.xml):
STYLE_TEXT = 0          # Normal left-aligned text with thin border
STYLE_TEXT_CENTER = 1   # Normal centered text
STYLE_HEADER = 2        # Deep teal header (#0F766E) + white bold text
STYLE_BOLD = 3          # Bold product title / label
STYLE_QTY = 4           # Quantity (#,##0.##)
STYLE_INT = 5           # Integer count (0)
STYLE_CURRENCY = 6      # Currency ("¥"#,##0.00)
STYLE_CURRENCY_BEST = 7 # Lowest-price mint highlight + teal bold currency
STYLE_PCT_GOOD = 8      # Price drop / neutral percentage (+0.0%;-0.0%;0.0%)
STYLE_PCT_WARN = 9      # Price rise warning amber percentage
STYLE_LINK = 10         # Clickable blue underlined hyperlink
STYLE_BEST_TEXT = 11    # Rank #1 row soft mint text cell
STYLE_WARN_TEXT = 12    # MOQ mismatch soft amber text cell
STYLE_TOTAL_LABEL = 13  # Footer total label (gray fill + bold + top/bottom border)
STYLE_TOTAL_INT = 14    # Footer total integer count
STYLE_TOTAL_CURR = 15   # Footer total currency


def sanitize_excel_text(value: Any, *, max_len: int = 1000) -> str:
    """Strip illegal XML control chars and neutralize formula-injection prefixes."""
    if value is None:
        return ""
    cleaned = ILLEGAL_XML_CHARS_RE.sub("", str(value)).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    if FORMULA_INJECTION_RE.match(cleaned):
        cleaned = "'" + cleaned
    return cleaned


def _col_letter(col_idx_1based: int) -> str:
    out = []
    n = col_idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def _display_width(text: str) -> float:
    w = 0.0
    for ch in text:
        eaw = unicodedata.east_asian_width(ch)
        w += 2.05 if eaw in ("W", "F") else 1.05
    return w


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if num != num or num in (float("inf"), float("-inf")):
        return None
    return num


def _safe_external_url(raw_url: Any) -> str:
    url = ILLEGAL_XML_CHARS_RE.sub("", str(raw_url or "")).strip()
    if url.startswith(("http://", "https://")) and len(url) <= 2048:
        return url
    return ""


class _SheetBuilder:
    """Lightweight OpenXML worksheet builder with column auto-sizing and native hyperlinks."""

    def __init__(
        self,
        title: str,
        headers: list[tuple[str, float, float]],
        *,
        tab_selected: bool = False,
    ) -> None:
        self.title = title
        self.headers = headers
        self.tab_selected = tab_selected
        self.col_widths: list[float] = [
            max(min_w, min(max_w, _display_width(h) + 4.0))
            for h, min_w, max_w in headers
        ]
        self.rows_xml: list[str] = []
        self.hyperlinks: list[tuple[str, str]] = []
        self.row_count = 0
        self.add_row(
            [{"type": "str", "value": h, "style": STYLE_HEADER} for h, _, _ in headers],
            height=26.0,
            raw_header=True,
        )

    def add_row(
        self,
        cells: list[dict[str, Any]],
        *,
        height: float = 21.0,
        raw_header: bool = False,
    ) -> int:
        self.row_count += 1
        r_idx = self.row_count
        cell_fragments: list[str] = []

        for c_idx, cell in enumerate(cells, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            style = int(cell.get("style", STYLE_TEXT))
            ctype = cell.get("type", "str")
            link_url = _safe_external_url(cell.get("url"))
            if link_url:
                self.hyperlinks.append((ref, link_url))

            if ctype == "num":
                num = _safe_float(cell.get("value"))
                if num is None:
                    cell_fragments.append(f'<c r="{ref}" s="{style}"/>')
                    disp = ""
                else:
                    num_txt = f"{num:.6f}".rstrip("0").rstrip(".") if num % 1 else str(int(num))
                    cell_fragments.append(f'<c r="{ref}" s="{style}"><v>{num_txt}</v></c>')
                    disp = f"¥{num:,.2f}"
            elif ctype == "formula":
                formula = str(cell.get("formula") or "").strip()
                cached = _safe_float(cell.get("value"))
                v_txt = f"{(cached or 0.0):.2f}"
                cell_fragments.append(
                    f'<c r="{ref}" s="{style}"><f>{xml_escape(formula)}</f><v>{v_txt}</v></c>'
                )
                disp = f"¥{(cached or 0.0):,.2f}"
            else:
                raw_val = cell.get("value")
                txt = (
                    ILLEGAL_XML_CHARS_RE.sub("", str(raw_val or "")).strip()
                    if raw_header
                    else sanitize_excel_text(raw_val)
                )
                if not txt:
                    cell_fragments.append(f'<c r="{ref}" s="{style}"/>')
                else:
                    esc_txt = xml_escape(txt)
                    cell_fragments.append(
                        f'<c r="{ref}" s="{style}" t="inlineStr">'
                        f'<is><t xml:space="preserve">{esc_txt}</t></is></c>'
                    )
                disp = txt

            if disp and c_idx <= len(self.col_widths):
                _, min_w, max_w = self.headers[c_idx - 1]
                cand_w = min(max_w, max(min_w, _display_width(disp) + 3.2))
                if cand_w > self.col_widths[c_idx - 1]:
                    self.col_widths[c_idx - 1] = cand_w

        self.rows_xml.append(
            f'<row r="{r_idx}" ht="{height:.1f}" customHeight="1">'
            + "".join(cell_fragments)
            + "</row>"
        )
        return r_idx

    def to_xml_and_rels(self, *, auto_filter_last_row: int | None = None) -> tuple[str, str]:
        last_col = _col_letter(len(self.headers))
        dim_ref = f"A1:{last_col}{max(1, self.row_count)}"
        tab_sel = ' tabSelected="1"' if self.tab_selected else ""

        cols_xml = "<cols>" + "".join(
            f'<col min="{idx}" max="{idx}" width="{w:.2f}" customWidth="1"/>'
            for idx, w in enumerate(self.col_widths, start=1)
        ) + "</cols>"

        filter_row = auto_filter_last_row if auto_filter_last_row is not None else self.row_count
        auto_filter_xml = (
            f'<autoFilter ref="A1:{last_col}{max(1, filter_row)}"/>'
            if filter_row >= 1
            else ""
        )

        hyperlinks_xml = ""
        rels_xml = ""
        if self.hyperlinks:
            hl_nodes = []
            rel_nodes = []
            for idx, (cell_ref, url) in enumerate(self.hyperlinks, start=1):
                rid = f"rId{idx}"
                hl_nodes.append(f'<hyperlink ref="{cell_ref}" r:id="{rid}"/>')
                rel_nodes.append(
                    f'<Relationship Id="{rid}" '
                    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
                    f'Target="{xml_escape(url, {"\"": "&quot;"})}" TargetMode="External"/>'
                )
            hyperlinks_xml = "<hyperlinks>" + "".join(hl_nodes) + "</hyperlinks>"
            rels_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(rel_nodes)
                + "</Relationships>"
            )

        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<dimension ref="{dim_ref}"/>'
            f'<sheetViews><sheetView{tab_sel} workbookViewId="0">'
            '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
            '<selection pane="bottomLeft" activeCell="A2" sqref="A2"/>'
            "</sheetView></sheetViews>"
            '<sheetFormatPr defaultRowHeight="21"/>'
            f"{cols_xml}"
            "<sheetData>" + "".join(self.rows_xml) + "</sheetData>"
            f"{auto_filter_xml}"
            f"{hyperlinks_xml}"
            "</worksheet>"
        )
        return sheet_xml, rels_xml


def _build_styles_xml() -> str:
    """Construct strict ECMA-376 `xl/styles.xml` (order: numFmts, fonts, fills, borders, cellStyleXfs, cellXfs, cellStyles)."""
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="3">'
        '<numFmt numFmtId="164" formatCode="&quot;¥&quot;#,##0.00"/>'
        '<numFmt numFmtId="165" formatCode="#,##0.##"/>'
        '<numFmt numFmtId="166" formatCode="+0.0%;-0.0%;0.0%"/>'
        "</numFmts>"
        '<fonts count="6">'
        '<font><sz val="10"/><color rgb="FF0F172A"/><name val="Microsoft YaHei"/></font>'
        '<font><b/><sz val="10.5"/><color rgb="FFFFFFFF"/><name val="Microsoft YaHei"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0F172A"/><name val="Microsoft YaHei"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0F766E"/><name val="Microsoft YaHei"/></font>'
        '<font><u/><sz val="10"/><color rgb="FF1D4ED8"/><name val="Microsoft YaHei"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFB45309"/><name val="Microsoft YaHei"/></font>'
        "</fonts>"
        '<fills count="6">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF0F766E"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFECFDF5"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFFFFBEB"/><bgColor indexed="64"/></patternFill></fill>'
        "</fills>"
        '<borders count="3">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border>'
        '<left style="thin"><color rgb="FFE2E8F0"/></left>'
        '<right style="thin"><color rgb="FFE2E8F0"/></right>'
        '<top style="thin"><color rgb="FFE2E8F0"/></top>'
        '<bottom style="thin"><color rgb="FFE2E8F0"/></bottom>'
        "<diagonal/>"
        "</border>"
        '<border>'
        '<left style="thin"><color rgb="FFCBD5E1"/></left>'
        '<right style="thin"><color rgb="FFCBD5E1"/></right>'
        '<top style="medium"><color rgb="FF0F766E"/></top>'
        '<bottom style="double"><color rgb="FF0F766E"/></bottom>'
        "<diagonal/>"
        "</border>"
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="16">'
        # 0: STYLE_TEXT
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>'
        # 1: STYLE_TEXT_CENTER
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        # 2: STYLE_HEADER
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        # 3: STYLE_BOLD
        '<xf numFmtId="0" fontId="2" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>'
        # 4: STYLE_QTY
        '<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        # 5: STYLE_INT
        '<xf numFmtId="1" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        # 6: STYLE_CURRENCY
        '<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        # 7: STYLE_CURRENCY_BEST
        '<xf numFmtId="164" fontId="3" fillId="4" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        # 8: STYLE_PCT_GOOD
        '<xf numFmtId="166" fontId="3" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        # 9: STYLE_PCT_WARN
        '<xf numFmtId="166" fontId="5" fillId="5" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        # 10: STYLE_LINK
        '<xf numFmtId="0" fontId="4" fillId="0" borderId="1" xfId="0" applyFont="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>'
        # 11: STYLE_BEST_TEXT
        '<xf numFmtId="0" fontId="0" fillId="4" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>'
        # 12: STYLE_WARN_TEXT
        '<xf numFmtId="0" fontId="5" fillId="5" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        # 13: STYLE_TOTAL_LABEL
        '<xf numFmtId="0" fontId="2" fillId="3" borderId="2" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment vertical="center"/></xf>'
        # 14: STYLE_TOTAL_INT
        '<xf numFmtId="1" fontId="2" fillId="3" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="center" vertical="center"/></xf>'
        # 15: STYLE_TOTAL_CURR
        '<xf numFmtId="164" fontId="3" fillId="3" borderId="2" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"><alignment horizontal="right" vertical="center"/></xf>'
        "</cellXfs>"
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )


def build_comparison_xlsx(payload: dict[str, Any]) -> bytes:
    """Build a multi-worksheet `.xlsx` binary workbook from Multi-Agent Hub summaries."""
    raw_summaries = payload.get("summaries")
    if not isinstance(raw_summaries, list) or not raw_summaries:
        raise ValueError("无可导出的核价结果（summaries 为空）")

    summary_sheet = _SheetBuilder(
        "采购核价汇总",
        [
            ("序号", 6.0, 8.0),
            ("商品/原料名称", 18.0, 34.0),
            ("目标规格", 14.0, 28.0),
            ("目标单位", 10.0, 14.0),
            ("计划采购量", 12.0, 16.0),
            ("合格样本", 10.0, 12.0),
            ("最低单价", 13.0, 18.0),
            ("中位单价", 13.0, 18.0),
            ("市场均价", 13.0, 18.0),
            ("最高单价", 13.0, 18.0),
            ("较上期涨跌", 12.0, 15.0),
            ("预估最低总额", 15.0, 20.0),
            ("预估均价总额", 15.0, 20.0),
            ("首选渠道 / 供应商", 18.0, 34.0),
            ("首选货源链接", 15.0, 22.0),
            ("行情核验摘要", 22.0, 48.0),
        ],
        tab_selected=True,
    )

    detail_sheet = _SheetBuilder(
        "全渠道比价明细",
        [
            ("目标商品", 16.0, 30.0),
            ("比价排名", 9.5, 11.0),
            ("来源渠道", 13.0, 20.0),
            ("店铺 / 供应商", 16.0, 30.0),
            ("商品标题", 26.0, 52.0),
            ("规格 / SKU属性", 16.0, 32.0),
            ("原始报价", 14.0, 22.0),
            ("命中阶梯", 14.0, 22.0),
            ("折合单价", 13.0, 18.0),
            ("核算单位", 10.0, 13.0),
            ("起订量(MOQ)", 12.0, 18.0),
            ("MOQ匹配", 11.0, 14.0),
            ("深采核实", 10.0, 13.0),
            ("单价换算与审核依据", 24.0, 48.0),
            ("货源直达链接", 22.0, 45.0),
        ],
        tab_selected=False,
    )

    total_samples = 0
    total_est_min = 0.0
    total_est_mean = 0.0
    has_any_budget = False
    valid_product_rows = 0

    for idx, item in enumerate(raw_summaries, start=1):
        if not isinstance(item, dict):
            continue
        valid_product_rows += 1
        pname = str(item.get("product_name") or f"商品#{idx}")
        t_unit = str(item.get("target_unit") or "元/件")
        p_qty = _safe_float(item.get("purchase_qty"))
        offers = item.get("offers") if isinstance(item.get("offers"), list) else []
        sorted_offers = sorted(
            [o for o in offers if isinstance(o, dict)],
            key=lambda x: (
                0 if x.get("moq_compatible", True) is not False else 1,
                _safe_float(x.get("unit_price")) if _safe_float(x.get("unit_price")) is not None else 1e15,
            ),
        )

        offer_cnt = int(item.get("offer_count") or len(sorted_offers))
        total_samples += offer_cnt
        min_p = _safe_float(item.get("min_price"))
        med_p = _safe_float(item.get("median_price"))
        mean_p = _safe_float(item.get("mean_price"))
        max_p = _safe_float(item.get("max_price"))

        best_offer = sorted_offers[0] if sorted_offers else {}
        rep_spec = str(item.get("target_spec") or best_offer.get("spec") or "")
        best_vendor_parts = [
            str(best_offer.get("platform_label") or "").strip(),
            str(best_offer.get("shop_name") or "").strip(),
        ]
        best_vendor = " · ".join(p for p in best_vendor_parts if p)
        best_url = _safe_external_url(best_offer.get("url"))

        trend_obj = item.get("trend") if isinstance(item.get("trend"), dict) else {}
        delta_pct = _safe_float(trend_obj.get("delta_pct"))
        delta_ratio = (delta_pct / 100.0) if delta_pct is not None else None
        pct_style = (
            STYLE_PCT_WARN
            if (delta_pct is not None and delta_pct >= 5.0)
            else STYLE_PCT_GOOD
        )

        excel_row_num = summary_sheet.row_count + 1
        if p_qty is not None and p_qty > 0 and min_p is not None and mean_p is not None:
            has_any_budget = True
            est_min_val = round(p_qty * min_p, 2)
            est_mean_val = round(p_qty * mean_p, 2)
            total_est_min += est_min_val
            total_est_mean += est_mean_val
            est_min_cell: dict[str, Any] = {
                "type": "formula",
                "formula": f"ROUND(E{excel_row_num}*G{excel_row_num},2)",
                "value": est_min_val,
                "style": STYLE_CURRENCY_BEST,
            }
            est_mean_cell: dict[str, Any] = {
                "type": "formula",
                "formula": f"ROUND(E{excel_row_num}*I{excel_row_num},2)",
                "value": est_mean_val,
                "style": STYLE_CURRENCY,
            }
        else:
            est_min_cell = {"type": "num", "value": None, "style": STYLE_CURRENCY}
            est_mean_cell = {"type": "num", "value": None, "style": STYLE_CURRENCY}

        summary_sheet.add_row(
            [
                {"type": "num", "value": valid_product_rows, "style": STYLE_INT},
                {"type": "str", "value": pname, "style": STYLE_BOLD},
                {"type": "str", "value": rep_spec, "style": STYLE_TEXT},
                {"type": "str", "value": t_unit, "style": STYLE_TEXT_CENTER},
                {"type": "num", "value": p_qty, "style": STYLE_QTY},
                {"type": "num", "value": offer_cnt, "style": STYLE_INT},
                {
                    "type": "num",
                    "value": min_p,
                    "style": STYLE_CURRENCY_BEST if min_p is not None else STYLE_CURRENCY,
                },
                {"type": "num", "value": med_p, "style": STYLE_CURRENCY},
                {"type": "num", "value": mean_p, "style": STYLE_CURRENCY},
                {"type": "num", "value": max_p, "style": STYLE_CURRENCY},
                {"type": "num", "value": delta_ratio, "style": pct_style},
                est_min_cell,
                est_mean_cell,
                {"type": "str", "value": best_vendor, "style": STYLE_TEXT},
                {
                    "type": "str",
                    "value": "打开首选货源 ↗" if best_url else "",
                    "url": best_url,
                    "style": STYLE_LINK if best_url else STYLE_TEXT,
                },
                {"type": "str", "value": item.get("notes") or "", "style": STYLE_TEXT},
            ]
        )

        for rank, offer in enumerate(sorted_offers, start=1):
            is_best = rank == 1 and offer.get("moq_compatible", True) is not False
            moq_ok = offer.get("moq_compatible", True) is not False
            base_txt_style = STYLE_BEST_TEXT if is_best else STYLE_TEXT
            u_price = _safe_float(offer.get("unit_price"))
            o_url = _safe_external_url(offer.get("url"))
            detail_sheet.add_row(
                [
                    {"type": "str", "value": pname, "style": STYLE_BOLD if is_best else STYLE_TEXT},
                    {"type": "num", "value": rank, "style": STYLE_INT},
                    {"type": "str", "value": offer.get("platform_label") or "", "style": base_txt_style},
                    {"type": "str", "value": offer.get("shop_name") or "", "style": base_txt_style},
                    {"type": "str", "value": offer.get("title") or "", "style": base_txt_style},
                    {"type": "str", "value": offer.get("spec") or "", "style": base_txt_style},
                    {"type": "str", "value": offer.get("raw_price") or "", "style": base_txt_style},
                    {"type": "str", "value": offer.get("tier_applied") or "", "style": base_txt_style},
                    {
                        "type": "num",
                        "value": u_price,
                        "style": STYLE_CURRENCY_BEST if is_best else STYLE_CURRENCY,
                    },
                    {"type": "str", "value": offer.get("unit") or t_unit, "style": STYLE_TEXT_CENTER},
                    {"type": "str", "value": offer.get("moq") or "", "style": base_txt_style},
                    {
                        "type": "str",
                        "value": "匹配" if moq_ok else "起批超量",
                        "style": STYLE_TEXT_CENTER if moq_ok else STYLE_WARN_TEXT,
                    },
                    {
                        "type": "str",
                        "value": "详情深采" if offer.get("detail_enriched") else "列表提取",
                        "style": STYLE_TEXT_CENTER,
                    },
                    {"type": "str", "value": offer.get("reason") or "", "style": base_txt_style},
                    {
                        "type": "str",
                        "value": o_url,
                        "url": o_url,
                        "style": STYLE_LINK if o_url else STYLE_TEXT,
                    },
                ]
            )

    if valid_product_rows == 0:
        raise ValueError("无可导出的有效商品核价记录")

    last_data_row = summary_sheet.row_count
    # Append executive footer total row with real Excel SUM() formulas
    summary_sheet.add_row(
        [
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "合计", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": f"共 {valid_product_rows} 项物料", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {
                "type": "formula",
                "formula": f"SUM(F2:F{last_data_row})",
                "value": float(total_samples),
                "style": STYLE_TOTAL_INT,
            },
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            (
                {
                    "type": "formula",
                    "formula": f"SUM(L2:L{last_data_row})",
                    "value": round(total_est_min, 2),
                    "style": STYLE_TOTAL_CURR,
                }
                if has_any_budget
                else {"type": "str", "value": "—", "style": STYLE_TOTAL_LABEL}
            ),
            (
                {
                    "type": "formula",
                    "formula": f"SUM(M2:M{last_data_row})",
                    "value": round(total_est_mean, 2),
                    "style": STYLE_TOTAL_CURR,
                }
                if has_any_budget
                else {"type": "str", "value": "—", "style": STYLE_TOTAL_LABEL}
            ),
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
            {"type": "str", "value": "", "style": STYLE_TOTAL_LABEL},
        ],
        height=24.0,
    )

    if detail_sheet.row_count == 1:
        detail_sheet.add_row(
            [{"type": "str", "value": "暂无已核验的明细报价记录", "style": STYLE_TEXT}]
            + [{"type": "str", "value": "", "style": STYLE_TEXT} for _ in range(14)]
        )

    sheet1_xml, sheet1_rels = summary_sheet.to_xml_and_rels(
        auto_filter_last_row=last_data_row
    )
    sheet2_xml, sheet2_rels = detail_sheet.to_xml_and_rels()

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/worksheets/sheet2.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        '<sheet name="采购核价汇总" sheetId="1" r:id="rId1"/>'
        '<sheet name="全渠道比价明细" sheetId="2" r:id="rId2"/>'
        "</sheets>"
        "</workbook>"
    )

    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet2.xml"/>'
        '<Relationship Id="rId3" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zf.writestr("xl/styles.xml", _build_styles_xml())
        zf.writestr("xl/worksheets/sheet1.xml", sheet1_xml)
        zf.writestr("xl/worksheets/sheet2.xml", sheet2_xml)
        if sheet1_rels:
            zf.writestr("xl/worksheets/_rels/sheet1.xml.rels", sheet1_rels)
        if sheet2_rels:
            zf.writestr("xl/worksheets/_rels/sheet2.xml.rels", sheet2_rels)
    return buf.getvalue()
