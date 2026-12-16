"""Zero-dependency BOM / procurement list parser supporting .xlsx, .csv (UTF-8/GB18030), and TSV/text paste."""

from __future__ import annotations

import base64
import csv
import io
import re
import xml.etree.ElementTree as ET
import zipfile
from typing import Any

HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "name": (
        "商品名称",
        "商品名",
        "原料名称",
        "原料名",
        "原料",
        "物料名称",
        "物料",
        "品名",
        "产品名称",
        "产品",
        "名称",
        "name",
        "product",
        "product_name",
        "material",
        "item",
    ),
    "spec": (
        "目标规格",
        "规格型号",
        "规格",
        "型号",
        "牌号",
        "纯度",
        "目数",
        "参数",
        "等级",
        "备注",
        "说明",
        "spec",
        "specification",
        "grade",
        "model",
    ),
    "quantity": (
        "计划采购量",
        "采购数量",
        "采购量",
        "需求数量",
        "需求量",
        "计划量",
        "订购量",
        "数量",
        "用量",
        "重量",
        "quantity",
        "qty",
        "amount",
    ),
    "unit": (
        "目标单位",
        "核算单位",
        "计价单位",
        "计量单位",
        "单位",
        "unit",
        "target_unit",
    ),
}

QTY_UNIT_RE = re.compile(
    r"^\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*([a-zA-Z\u4e00-\u9fa5/]{0,6})\s*$"
)
INLINE_TAIL_QTY_RE = re.compile(
    r"(?:采购|需求|数量)?\s*(\d+(?:\.\d+)?)\s*(吨|t|千克|公斤|kg|克|g|斤|件|个|支|袋|包|桶|箱|瓶|升|l)\s*$",
    re.IGNORECASE,
)


def decode_tabular_bytes(raw: bytes) -> str:
    """Decode CSV/TSV bytes supporting UTF-8-SIG, UTF-8, and Chinese Windows Excel GB18030."""
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _col_letters_to_index(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if "A" <= ch <= "Z":
            idx = idx * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            idx = idx * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(0, idx - 1)


def parse_xlsx_bytes(raw: bytes) -> list[list[str]]:
    """Parse first worksheet of an OpenXML .xlsx file using standard library zipfile + ElementTree."""
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for elem in ss_root.iter():
                if elem.tag.endswith("}si") or elem.tag == "si":
                    parts = [
                        t.text or ""
                        for t in elem.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    shared_strings.append("".join(parts).strip())

        sheet_candidates = sorted(
            n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
        )
        if not sheet_candidates:
            raise ValueError("Excel (.xlsx) 文件中未找到工作表")

        sheet_root = ET.fromstring(zf.read(sheet_candidates[0]))
        rows_out: list[list[str]] = []

        for row_el in sheet_root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_cells: dict[int, str] = {}
            max_col = -1
            for c_el in row_el:
                if not (c_el.tag.endswith("}c") or c_el.tag == "c"):
                    continue
                ref = str(c_el.attrib.get("r") or "")
                col_idx = _col_letters_to_index(ref) if ref else (max_col + 1)
                ctype = str(c_el.attrib.get("t") or "")
                val_str = ""
                if ctype == "inlineStr":
                    t_parts = [
                        t.text or ""
                        for t in c_el.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    ]
                    val_str = "".join(t_parts).strip()
                else:
                    v_el = next(
                        (ch for ch in c_el if ch.tag.endswith("}v") or ch.tag == "v"),
                        None,
                    )
                    raw_v = (v_el.text or "").strip() if v_el is not None else ""
                    if ctype == "s" and raw_v.isdigit():
                        s_idx = int(raw_v)
                        val_str = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                    else:
                        val_str = raw_v
                row_cells[col_idx] = val_str
                if col_idx > max_col:
                    max_col = col_idx

            if max_col >= 0:
                ordered = [row_cells.get(i, "").strip() for i in range(max_col + 1)]
                if any(ordered):
                    rows_out.append(ordered)

        return rows_out


def parse_delimited_text(text: str) -> list[list[str]]:
    """Parse CSV, TSV (Excel copy-paste), or plain lines into rows."""
    cleaned_lines = [line for line in (text or "").splitlines() if line.strip()]
    if not cleaned_lines:
        return []
    sample = "\n".join(cleaned_lines[:10])
    if "\t" in sample:
        delim = "\t"
    elif sample.count(",") >= len(cleaned_lines[:5]):
        delim = ","
    elif sample.count(";") >= len(cleaned_lines[:5]):
        delim = ";"
    elif "，" in sample:
        cleaned_lines = [ln.replace("，", ",") for ln in cleaned_lines]
        delim = ","
    else:
        return [[ln.strip()] for ln in cleaned_lines]

    reader = csv.reader(cleaned_lines, delimiter=delim)
    return [[cell.strip() for cell in row] for row in reader if any(c.strip() for c in row)]


def normalize_unit_and_qty(
    raw_qty: Any,
    raw_unit: str,
    spec_hint: str = "",
) -> tuple[float | None, str]:
    """Normalize procurement quantity and unit into Hub standard format (e.g. '元/kg', '元/件')."""
    qty_num: float | None = None
    inline_unit = ""

    if isinstance(raw_qty, (int, float)) and not isinstance(raw_qty, bool):
        if raw_qty > 0:
            qty_num = float(raw_qty)
    elif raw_qty is not None:
        q_str = str(raw_qty).strip()
        m = QTY_UNIT_RE.match(q_str)
        if m:
            val = float(m.group(1).replace(",", ""))
            if val > 0:
                qty_num = val
            inline_unit = m.group(2).strip()

    u_raw = (raw_unit or inline_unit or "").strip()
    u_clean = u_raw.replace("人民币", "").replace("RMB", "").replace("CNY", "").strip()
    if u_clean.startswith(("元/", "¥/", "￥/")):
        u_clean = u_clean.split("/", 1)[1].strip()
    u_low = u_clean.lower()

    if u_low in ("kg", "千克", "公斤"):
        return qty_num, "元/kg"
    if u_low in ("t", "吨"):
        # Convert tons to kg so unit comparison across 1688/B2B stays unified in 元/kg
        if qty_num is not None:
            return round(qty_num * 1000.0, 4), "元/kg"
        return None, "元/kg"
    if u_low in ("g", "克"):
        if qty_num is not None:
            return round(qty_num / 1000.0, 6), "元/kg"
        return None, "元/kg"
    if u_low == "斤":
        if qty_num is not None:
            return round(qty_num * 0.5, 4), "元/kg"
        return None, "元/kg"
    if u_low in ("件", "个", "支", "套", "瓶", "台", "只", "盒", "箱", "袋", "桶", "升", "l"):
        u_disp = "L" if u_low == "l" else u_clean
        return qty_num, f"元/{u_disp}"

    # Infer from spec hint if unit was omitted
    if any(k in (spec_hint or "").lower() for k in ("kg", "千克", "公斤", "目", "颗粒", "粉", "树脂")):
        return qty_num, "元/kg"
    return qty_num, "元/件"


def _detect_header_mapping(first_row: list[str]) -> tuple[bool, dict[str, int]]:
    mapping: dict[str, int] = {}
    for col_idx, cell in enumerate(first_row):
        norm = re.sub(r"[\s()（）【】\[\]:：*]+", "", cell).lower()
        if not norm:
            continue
        for field, aliases in HEADER_ALIASES.items():
            if field in mapping:
                continue
            if any(norm == a or (len(a) >= 2 and a in norm) for a in aliases):
                mapping[field] = col_idx
                break

    is_header = "name" in mapping or len(mapping) >= 2
    if is_header and "name" not in mapping:
        # Pick the first unmapped column as product name
        used = set(mapping.values())
        for idx in range(len(first_row)):
            if idx not in used:
                mapping["name"] = idx
                break
    return is_header, mapping


def rows_to_bom_items(rows: list[list[str]], max_items: int = 100) -> list[dict[str, Any]]:
    """Convert raw 2D tabular rows into normalized procurement items."""
    if not rows:
        return []

    is_header, col_map = _detect_header_mapping(rows[0])
    data_rows = rows[1:] if is_header else rows
    if not is_header:
        col_map = {"name": 0, "spec": 1, "quantity": 2, "unit": 3}

    items: list[dict[str, Any]] = []
    for row in data_rows:
        if not row or not any(c.strip() for c in row):
            continue

        def _cell(key: str) -> str:
            idx = col_map.get(key, -1)
            return row[idx].strip() if 0 <= idx < len(row) else ""

        if len(row) == 1 and not is_header:
            # Single-column free text line like: "滑石粉 1250目 200kg"
            line = row[0].strip()
            raw_qty_str = ""
            raw_unit_str = ""
            m_tail = INLINE_TAIL_QTY_RE.search(line)
            if m_tail:
                raw_qty_str = m_tail.group(1)
                raw_unit_str = m_tail.group(2)
                line = line[: m_tail.start()].strip(" ,，;；-—")
            parts = line.split(maxsplit=1)
            name = parts[0].strip() if parts else ""
            spec = parts[1].strip() if len(parts) > 1 else ""
            qty, unit = normalize_unit_and_qty(raw_qty_str, raw_unit_str, spec_hint=f"{name} {spec}")
        else:
            name = _cell("name")
            spec = _cell("spec")
            raw_q = _cell("quantity")
            raw_u = _cell("unit")
            # Ignore summary/footer rows in Excel like "合计" / "总计"
            if not name or name in ("合计", "总计", "小计", "备注", "说明", "序号"):
                continue
            qty, unit = normalize_unit_and_qty(raw_q, raw_u, spec_hint=f"{name} {spec}")

        if not name:
            continue
        items.append(
            {
                "name": name[:80],
                "spec": spec[:120],
                "quantity": qty,
                "unit": unit,
            }
        )
        if len(items) >= max_items:
            break

    return items


def parse_bom_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse BOM items from uploaded base64 file (.xlsx / .csv / .tsv) or pasted text."""
    file_name = str(payload.get("fileName") or "").strip().lower()
    file_b64 = str(payload.get("fileBase64") or "").strip()
    raw_text = str(payload.get("text") or "").strip()

    if file_b64:
        if "," in file_b64 and file_b64.startswith("data:"):
            file_b64 = file_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(file_b64)
        if file_name.endswith(".xlsx") or raw_bytes[:4] == b"PK\x03\x04":
            rows = parse_xlsx_bytes(raw_bytes)
        elif file_name.endswith(".xls"):
            raise ValueError("旧版二进制 .xls 请先在 Excel 中另存为 .xlsx 或 .csv（或直接全选复制粘贴表格内容）")
        else:
            rows = parse_delimited_text(decode_tabular_bytes(raw_bytes))
    elif raw_text:
        rows = parse_delimited_text(raw_text)
    else:
        raise ValueError("请上传 .xlsx / .csv 清单文件，或粘贴表格内容")

    items = rows_to_bom_items(rows)
    if not items:
        raise ValueError("未能从清单中识别出有效商品行，请检查包含「商品名称、规格、采购量、单位」列")
    return items
