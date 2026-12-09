# -*- coding: utf-8 -*-
"""file_reader.py —— 把"用户上传的文件"变成模型能读的一张卡。

为什么单独一层、不塞进 main_web：
  · 解析是**纯逻辑**：给一个路径，返回一个 dict。不起服务、不加载模型，能单测。
  · 同一个解析器要给两个调用方用：/upload 路由（上传那一刻）和将来的
    read_upload 翻页工具。两份实现必然漂移（项目里吃过这个亏）。

这张卡只放"结构"，不放全量：
  文件名 / 类型 / 行列数 / 每个列的名字+类型+缺失率 / 前 5 行。
  5 万行全塞进 prompt 是 30 万 token，一次请求就爆 —— 截断是功能，不是妥协。

落地契约（上传即转）：
  · 表格类文件同步生成标准 CSV：data.csv；Excel 每个 sheet 一份
    （data.csv、data.sheet2.csv…）。UTF-8 无 BOM、逗号、LF、单表头，
    单元格内换行压成空格 —— 后面 SCP 到 HDFS 再建 Hive 外部表。
  · 原件 original.* 永不覆盖；PDF/Word/Markdown/netCDF 不转 CSV。
  · 转换失败写进 card["landing_error"]，并清掉半截 CSV，绝不假装成功。

安全边界：
  · 扩展名白名单 + 50MB 上限，超了直接拒绝，不做"先存下来再说"。
  · 落盘只用 file_id，不用用户给的文件名（原名只用于显示）—— 防路径穿越。
"""
import csv
import json
import re
import uuid
from pathlib import Path

MAX_BYTES = 50 * 1024 * 1024
PREVIEW_ROWS = 5
SAMPLE_ROWS = 5000          # 类型/缺失率只在前 5000 行上统计，卡上要标明
MAX_COLS = 60               # 列太多只展示前 60 列，并注明"还有 N 列"
MAX_CELL = 40

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_ROOT = ROOT / "data" / "uploads"

TABLE_EXTS = {".csv", ".tsv", ".txt", ".tab", ".json", ".jsonl", ".xlsx", ".xls"}
DOC_EXTS = {".pdf", ".docx", ".md"}
ARRAY_EXTS = {".nc", ".nc4", ".cdf"}
ALLOWED_EXTS = TABLE_EXTS | DOC_EXTS | ARRAY_EXTS

_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "latin-1")


def _decode_sample(raw: bytes):
    """探测编码。中文 CSV 大量是 GBK，直接 utf-8 读会整列乱码。"""
    for enc in _ENCODINGS:
        try:
            return enc, raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return "latin-1", raw.decode("latin-1", "replace")


def _sniff_delim(text: str) -> str:
    """猜分隔符。取前 20 行交给 csv.Sniffer；猜不出来就比 tab 和逗号谁多，兜底逗号。"""
    head = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(head, delimiters=",\t;|").delimiter
    except Exception:
        if "\t" in head and head.count("\t") >= head.count(","):
            return "\t"
        return ","


def _infer_type(values):
    """推断一列的语义类型：int / float / date / str / id(文本) / empty。
    流程：先去空值 → 有一条形如 0xxx 就判 id(文本)（学号/编号不能被当成数字）→
    取前 500 个尝试转 float，≥95% 成功就是数值型，其中全是整数则 int →
    再看是否全是日期形态 → 兜底 str。
    """
    vals = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    if not vals:
        return "empty"
    sample = vals[:500]
    if any(re.fullmatch(r"0\d+", v) for v in sample):
        return "id(文本)"
    num = 0
    for v in sample:
        try:
            float(v.replace(",", ""))
            num += 1
        except ValueError:
            pass
    if num / len(sample) >= 0.95:
        if all(re.fullmatch(r"-?\d+", v) for v in sample):
            return "int"
        return "float"
    if all(re.fullmatch(r"\d{4}(-\d{2}(-\d{2})?)?([ T].*)?", v) for v in sample[:200]):
        return "date"
    return "str"


def _card_table(path: Path, ext: str, raw_head: bytes):
    """表格类文件的统一入口：分派到各自的 _card_xxx 实现，
    返回 {kind, encoding, delimiter, rows, cols, columns, preview}。
    流程：先探编码 → 按扩展名分派（json/jsonl/excel）→ 定分隔符 →
    只读前 5000 行做样本 → 按最大列宽补齐表头 → 逐列推类型和缺失率 → 取前 5 行做预览。
    """
    enc, text = _decode_sample(raw_head)
    if ext == ".json":
        return _card_json(path, enc)
    if ext == ".jsonl":
        return _card_jsonl(path, enc)
    if ext in (".xlsx", ".xls"):
        return _card_excel(path)

    sep = _sniff_delim(text)
    rows = []
    with path.open("r", encoding=enc, errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        header = next(reader, [])
        for row in reader:
            rows.append(row)
            if len(rows) >= SAMPLE_ROWS:
                break

    total_lines = 0
    with path.open("rb") as f:
        for _ in f:
            total_lines += 1
    total_rows = max(total_lines - 1, len(rows))

    width = max([len(header)] + [len(r) for r in rows[:200]]) if (header or rows) else 0
    header = list(header) + ["col%d" % i for i in range(len(header), width)]
    columns = []
    for i in range(width):
        col_vals = [r[i] if i < len(r) else "" for r in rows]
        missing = sum(1 for v in col_vals if str(v).strip() == "")
        columns.append({
            "name": header[i] or ("col%d" % i),
            "type": _infer_type(col_vals),
            "missing": round(100.0 * missing / max(len(col_vals), 1), 1),
        })

    preview = []
    for r in rows[:PREVIEW_ROWS]:
        preview.append([(str(v)[:MAX_CELL]) for v in (list(r) + [""] * width)[:width]])

    return {
        "kind": "table", "encoding": enc, "delimiter": sep,
        "rows": total_rows, "cols": width,
        "sampled": min(len(rows), SAMPLE_ROWS),
        "columns": columns, "preview": preview,
    }


def _card_json(path: Path, enc: str):
    """JSON → 卡片。只有「顶层是对象数组」才算可拍平的表；单个对象只给 note，不硬塞成表。
    流程：整体解析 → 若是 [{...},{...}] 就并集取键（保留首次出现顺序）→ 逐列推类型 → 取前 5 条预览。
    """
    data = json.loads(path.read_text(encoding=enc, errors="replace"))
    if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
        keys, seen = [], set()
        for item in data:
            if not isinstance(item, dict):
                continue
            for k in item:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        shown = keys[:MAX_COLS]
        rows = [[str(item.get(k, ""))[:MAX_CELL] if isinstance(item, dict) else ""
                 for k in shown] for item in data[:PREVIEW_ROWS]]
        cols = [{"name": k,
                 "type": _infer_type([str(d.get(k, "")) for d in data[:500]
                                      if isinstance(d, dict)]),
                 "missing": 0.0} for k in shown]
        return {"kind": "table", "encoding": enc, "delimiter": "",
                "rows": len(data), "cols": len(keys), "sampled": min(len(data), SAMPLE_ROWS),
                "columns": cols, "preview": rows}
    return {"kind": "json", "encoding": enc,
            "note": "JSON 对象，不是表结构；顶层键：" + "、".join(list(data)[:20]) if isinstance(data, dict)
                    else "JSON 数组，元素不是对象"}


def _card_jsonl(path: Path, enc: str):
    """JSONL → 卡片。逐行解析，一边累计字段并集、一边收样本和前 5 行。
    流程：每行 json.loads → 有一个不是对象就整份放弃 → 字段按首次出现顺序记 → 前 5000 条用于类型推断。
    """
    keys, seen = [], set()
    sample = []
    preview = []
    n = 0
    with path.open("r", encoding=enc, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                return {"kind": "jsonl", "encoding": enc, "note": "每行不是 JSON 对象"}
            n += 1
            for k in item:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
            if len(sample) < SAMPLE_ROWS:
                sample.append(item)
            if len(preview) < PREVIEW_ROWS:
                preview.append(item)
    if not keys:
        return {"kind": "jsonl", "encoding": enc, "note": "JSONL 里没有字段"}
    shown = keys[:MAX_COLS]
    rows = [[str(item.get(k, ""))[:MAX_CELL] for k in shown] for item in preview]
    cols = [{"name": k, "type": _infer_type([str(i.get(k, "")) for i in sample]),
             "missing": 0.0} for k in shown]
    return {"kind": "table", "encoding": enc, "delimiter": "jsonl",
            "rows": n, "cols": len(keys), "sampled": min(n, SAMPLE_ROWS),
            "columns": cols, "preview": rows}


def _cell_text(v) -> str:
    """单元格 → CSV 文本。换行压成空格：Hive TEXTFILE 一行一条记录，不能把一行撑成两行。"""
    if v is None:
        return ""
    if isinstance(v, (dict, list, tuple)):
        try:
            v = json.dumps(v, ensure_ascii=False)
        except Exception:
            v = str(v)
    return str(v).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def _is_blank_row(vals) -> bool:
    """整行是否全空（每个单元格 strip 后都为空）。Excel/CSV 里用来跳过空行。"""
    return not any(_cell_text(v).strip() for v in vals)


def _pad_header(header, width: int):
    """列数按整张表的最大宽度补齐；空表头用 colN，避免 Hive/CSV 少列。"""
    names = []
    for i in range(width):
        raw = _cell_text(header[i]).strip() if i < len(header) else ""
        names.append(raw or ("col%d" % (i + 1)))
    return names


def _write_csv_file(out_path: Path, header, rows, width: int):
    """写标准落地 CSV：UTF-8 无 BOM、逗号、单表头、LF、单元格内换行压空格。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    names = _pad_header(header, width)
    n = 0
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=",", quotechar='"', quoting=csv.QUOTE_MINIMAL,
                       lineterminator="\n")
        w.writerow(names)
        for row in rows:
            vals = [_cell_text(row[i]) if i < len(row) else "" for i in range(width)]
            w.writerow(vals)
            n += 1
    return n, names


def _trim_trailing_empty(vals):
    """去掉行尾连续的空单元格。Excel 常把整行读到最大列宽，尾部一堆 None。
    只切尾部，不动中间的洞。
    """
    vals = list(vals)
    while vals and _cell_text(vals[-1]).strip() == "":
        vals.pop()
    return vals


def _excel_sheets(path: Path):
    """扫描 Excel 的所有非空工作表。返回主表信息 + 每张表的真实行数。"""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    found = []
    try:
        for ws in wb.worksheets:
            header_raw = None
            width = 0
            n = 0
            sample = []
            preview = []
            for row in ws.iter_rows(values_only=True):
                vals = _trim_trailing_empty(row) if row is not None else []
                if header_raw is None:
                    if _is_blank_row(vals):
                        continue
                    header_raw = vals
                    width = len(vals)
                    continue
                if _is_blank_row(vals):
                    continue
                width = max(width, len(vals))
                n += 1
                if len(sample) < SAMPLE_ROWS:
                    sample.append(vals)
                if len(preview) < PREVIEW_ROWS:
                    padded = (vals + [""] * width)[:min(width, MAX_COLS)]
                    preview.append([_cell_text(v)[:MAX_CELL] for v in padded])
            if header_raw is None:
                continue
            names = _pad_header(header_raw, width)
            columns = []
            for i in range(min(width, MAX_COLS)):
                col_vals = [_cell_text(r[i]) if i < len(r) else "" for r in sample]
                missing = sum(1 for v in col_vals if str(v).strip() == "")
                columns.append({
                    "name": names[i],
                    "type": _infer_type(col_vals),
                    "missing": round(100.0 * missing / max(len(col_vals), 1), 1),
                })
            found.append({
                "name": ws.title, "rows": n, "cols": width,
                "header": names, "columns": columns,
                "preview": preview, "sampled": min(n, SAMPLE_ROWS),
            })
    finally:
        wb.close()
    return found


def _card_excel(path: Path):
    """Excel → 卡片。扫所有非空工作表，第一张作主表摊到顶层，其余只在 sheets 列表里留名字/行数/列数。
    流程：_excel_sheets 扫表 → 空表返回 note → 主表信息 + sheets 列表。
    """
    try:
        sheets = _excel_sheets(path)
    except ImportError:
        return {"kind": "excel", "note": "服务器没装 openpyxl，Excel 暂时读不了（需要 pip install openpyxl）"}
    except Exception as e:
        return {"kind": "excel", "note": "Excel 解析失败：%s" % e}
    if not sheets:
        return {"kind": "excel", "note": "Excel 里没有非空工作表"}
    p = sheets[0]
    return {"kind": "table", "encoding": "", "delimiter": "",
            "rows": p["rows"], "cols": p["cols"], "sampled": p["sampled"],
            "columns": p["columns"], "preview": p["preview"],
            "sheet": p["name"],
            "sheets": [{"name": s["name"], "rows": s["rows"], "cols": s["cols"],
                        "header": s["header"][:MAX_COLS]} for s in sheets]}


def _card_nc(path: Path):
    """netCDF → 卡片。多维数组拍不平成 CSV，所以只描述结构给模型看。
    流程：xarray 打开（不解码时间，省内存）→ 读 dims → 前 20 个变量取 dtype/dims/shape/units → 前 10 个全局属性。
    """
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        dims = {k: int(v) for k, v in ds.sizes.items()}
        variables = []
        for name, var in list(ds.data_vars.items())[:20]:
            variables.append({
                "name": name, "dtype": str(var.dtype),
                "dims": list(var.dims),
                "shape": list(var.shape),
                "units": str(var.attrs.get("units", "")),
            })
        return {"kind": "netcdf", "dims": dims, "variables": variables,
                "attrs": {k: str(v)[:80] for k, v in list(ds.attrs.items())[:10]}}


def _card_pdf(path: Path):
    """PDF → 卡片。只取页数和首页前 800 字摘录，够模型判断「这是份什么文档」。"""
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    text = (reader.pages[0].extract_text() or "")[:800] if len(reader.pages) else ""
    return {"kind": "pdf", "pages": len(reader.pages), "excerpt": text.strip()}


def _card_docx(path: Path):
    """Word → 卡片。统计非空段落数，取前 5 段拼成摘录（截断到 800 字）。"""
    from docx import Document
    doc = Document(str(path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return {"kind": "docx", "paragraphs": len(paras),
            "excerpt": "\n".join(paras[:5])[:800]}


def _convert_delimited(path: Path, enc: str, sep: str, out_path: Path):
    """CSV/TSV/TXT → 标准 CSV。先扫一遍求最大列宽和真实行数，再流式写第二遍。"""
    width = 0
    n = 0
    with path.open("r", encoding=enc, errors="replace", newline="") as f:
        reader = csv.reader(f, delimiter=sep)
        header = next(reader, [])
        width = len(header)
        for row in reader:
            width = max(width, len(row))
            n += 1

    if width < 1:
        raise ValueError("CSV 里没有表头/列")

    def rows():
        """第二次流式读，跳过表头逐行 yield（避免整表进内存）。"""
        with path.open("r", encoding=enc, errors="replace", newline="") as f:
            reader = csv.reader(f, delimiter=sep)
            next(reader, None)
            for row in reader:
                yield row

    written, names = _write_csv_file(out_path, header, rows(), width)
    if written != n:
        raise ValueError("CSV 行数对不上：扫描 %d 行，写入 %d 行" % (n, written))
    return {"rows": n, "cols": width, "header": names}


def _convert_json(path: Path, enc: str, out_path: Path):
    """JSON 数组 → 标准 CSV。要求顶层是对象数组才拍平，否则抛错（不产出半成品）。
    流程：并集取键 → 生成器按 keys 顺序摊平每条 dict → _write_csv_file 落地。
    """
    data = json.loads(path.read_text(encoding=enc, errors="replace"))
    if not isinstance(data, list) or not data or not all(isinstance(d, dict) for d in data):
        raise ValueError("JSON 顶层不是对象数组，不能拍平成表")
    keys, seen = [], set()
    for d in data:
        for k in d:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    if not keys:
        raise ValueError("JSON 数组里没有字段")

    def rows():
        """按 keys 顺序把每条 dict 摊平成一行。"""
        for d in data:
            yield [d.get(k, "") for k in keys]

    n, names = _write_csv_file(out_path, keys, rows(), len(keys))
    return {"rows": n, "cols": len(keys), "header": names}


def _convert_jsonl(path: Path, enc: str, out_path: Path):
    """JSONL → 标准 CSV。
    流程：先扫一遍收字段并集和真实行数 → 再流式写第二遍 → 最后校验「写入行数 == 扫描行数」，不等就抛错。
    """
    keys, seen = [], set()
    n = 0
    with path.open("r", encoding=enc, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if not isinstance(d, dict):
                raise ValueError("JSONL 里有不是对象的行")
            n += 1
            for k in d:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
    if not keys:
        raise ValueError("JSONL 里没有字段")

    def rows():
        """重读一遍文件，逐行解析后按 keys 顺序摊平。"""
        with path.open("r", encoding=enc, errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                yield [d.get(k, "") for k in keys]

    written, names = _write_csv_file(out_path, keys, rows(), len(keys))
    if written != n:
        raise ValueError("JSONL 行数对不上：扫描 %d 行，写入 %d 行" % (n, written))
    return {"rows": n, "cols": len(keys), "header": names}


def _convert_excel(path: Path, folder: Path, sheets=None):
    """每个 sheet 一个 CSV：data.csv、data.sheet2.csv …"""
    import openpyxl
    if not sheets:
        sheets = _excel_sheets(path)
    if not sheets:
        raise ValueError("Excel 里没有非空工作表")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    files = []
    try:
        for idx, s in enumerate(sheets, 1):
            ws = wb[s["name"]]
            csv_name = "data.csv" if idx == 1 else "data.sheet%d.csv" % idx

            def rows(ws=ws):
                """跳过表头之前的空行，之后逐行 yield（用默认参数绑 ws，避免闭包晚绑定）。"""
                header_seen = False
                for row in ws.iter_rows(values_only=True):
                    vals = list(row) if row is not None else []
                    if not header_seen:
                        if _is_blank_row(vals):
                            continue
                        header_seen = True
                        continue
                    if _is_blank_row(vals):
                        continue
                    yield vals

            written, names = _write_csv_file(folder / csv_name, s["header"], rows(), s["cols"])
            if written != s["rows"]:
                raise ValueError("工作表「%s」行数对不上：扫描 %d，写入 %d"
                                 % (s["name"], s["rows"], written))
            files.append({"csv": csv_name, "sheet": s["name"], "rows": written,
                          "cols": s["cols"], "header": names})
    finally:
        wb.close()
    return files


def _to_csv(card: dict, folder: Path) -> dict:
    """上传即转。成功返回 rows/cols/csv_path/landing；失败只返回 landing_error，不吞掉原件。"""
    if card.get("kind") != "table":
        return {}
    ext = str(card.get("ext", "")).lower()
    try:
        if ext in (".xlsx", ".xls"):
            files = _convert_excel(Path(card["path"]), folder, card.get("sheets"))
            card["sheets"] = [{"name": f["sheet"], "rows": f["rows"], "cols": f["cols"],
                               "header": f["header"], "csv": f["csv"]} for f in files]
            rows, cols = files[0]["rows"], files[0]["cols"]
        elif ext == ".json":
            info = _convert_json(Path(card["path"]), card.get("encoding") or "utf-8",
                                 folder / "data.csv")
            files = [{"csv": "data.csv", "sheet": "", "rows": info["rows"],
                      "cols": info["cols"], "header": info["header"]}]
            rows, cols = info["rows"], info["cols"]
        elif ext == ".jsonl":
            info = _convert_jsonl(Path(card["path"]), card.get("encoding") or "utf-8",
                                  folder / "data.csv")
            files = [{"csv": "data.csv", "sheet": "", "rows": info["rows"],
                      "cols": info["cols"], "header": info["header"]}]
            rows, cols = info["rows"], info["cols"]
        else:
            sep = card.get("delimiter") or ","
            if len(sep) != 1:
                sep = ","
            info = _convert_delimited(Path(card["path"]), card.get("encoding") or "utf-8",
                                      sep, folder / "data.csv")
            files = [{"csv": "data.csv", "sheet": "", "rows": info["rows"],
                      "cols": info["cols"], "header": info["header"]}]
            rows, cols = info["rows"], info["cols"]
    except Exception as e:
        for p in folder.glob("data*.csv"):
            try:
                p.unlink()
            except OSError:
                pass
        return {"landing_error": "转 CSV 失败：%s" % e}

    fid = card.get("file_id") or "upload"
    return {"rows": rows, "cols": cols,
            "csv_path": str(folder / "data.csv"),
            "landing": {"dir": str(folder),
                        "hdfs": "/hdfs/ocean/landing/%s" % fid,
                        "files": files}}


def build_hive_ddl(card: dict) -> str:
    """按落地 CSV 生成 ODS 外部表 DDL。物理列固定 c1..cN，中文展示名放注释。"""
    if card.get("kind") != "table":
        raise ValueError("只有表格类文件才有 Hive DDL（PDF/Word/netCDF 不转 CSV）")
    landing = card.get("landing") or {}
    files = landing.get("files") or []
    if not files:
        raise ValueError("这个文件还没有 CSV 落地，无法生成 DDL")
    fid = re.sub(r"[^0-9A-Za-z_]", "_", str(card.get("file_id") or "upload"))
    root = str(landing.get("hdfs") or ("/hdfs/ocean/landing/" + fid)).rstrip("/")
    blocks = []
    for i, f in enumerate(files, 1):
        cols = int(f.get("cols") or card.get("cols") or 0)
        if cols < 1:
            raise ValueError("这个 CSV 没有列，不能建 Hive 表")
        table = "ods_upload_%s" % fid if i == 1 else "ods_upload_%s_s%d" % (fid, i)
        location = root if len(files) == 1 else root + "/s%d" % i
        header = f.get("header") or []
        mapping = " / ".join("c%d=%s" % (j + 1, str(header[j])[:40])
                             for j in range(min(len(header), cols)))
        title = ("-- 工作表：%s\n" % f["sheet"]) if f.get("sheet") else ""
        coldefs = ",\n".join("  `c%d` string" % j for j in range(1, cols + 1))
        ddl = (
            "%s-- 文件：%s\n"
            "CREATE EXTERNAL TABLE IF NOT EXISTS %s (\n%s\n)\n"
            "ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'\n"
            "WITH SERDEPROPERTIES ('separatorChar'=',')\n"
            "STORED AS TEXTFILE\n"
            "LOCATION '%s'\n"
            "TBLPROPERTIES ('skip.header.line.count'='1');"
            % (title, f.get("csv", "?"), table, coldefs, location)
        )
        if mapping:
            ddl += "\n-- 列映射：%s" % mapping
        blocks.append(ddl)
    return "\n\n".join(blocks)


def store_upload(uid: str, filename: str, data: bytes) -> dict:
    """落盘 + 解析，返回卡片 dict。任何拒绝都抛 ValueError（run_tool 认得这个类型）。"""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise ValueError("不支持的文件类型 %s。支持：%s"
                         % (ext or "(无扩展名)", "、".join(sorted(ALLOWED_EXTS))))
    if len(data) == 0:
        raise ValueError("文件是空的（0 字节）")
    if len(data) > MAX_BYTES:
        raise ValueError("文件太大（%.1f MB），上限 %d MB"
                         % (len(data) / 1048576.0, MAX_BYTES // 1048576))

    file_id = uuid.uuid4().hex[:12]
    folder = UPLOAD_ROOT / uid / file_id
    folder.mkdir(parents=True, exist_ok=True)
    # 落盘名必须是 ASCII：netCDF4 的 C 库在 Windows 上打不开中文路径（实测报 FileNotFoundError）。
    # 展示用的原文件名在 card["name"] 里，两者本来就不该是同一个东西。
    path = folder / ("original" + ext)
    path.write_bytes(data)

    card = {"file_id": file_id, "name": Path(filename).name[:120], "ext": ext,
            "size": len(data), "path": str(path)}

    if ext in TABLE_EXTS:
        try:
            parsed = _card_table(path, ext, data[:262144])
        except Exception as e:
            raise ValueError("文件解析失败：%s" % e)
        card.update(parsed)
        landed = _to_csv(card, folder)
        if landed.get("landing_error"):
            card["landing_error"] = landed["landing_error"]
        else:
            card.update(landed)
    elif ext in ARRAY_EXTS:
        card.update(_card_nc(path))
    elif ext == ".pdf":
        card.update(_card_pdf(path))
    elif ext in (".docx", ".md"):
        card.update(_card_docx(path) if ext == ".docx"
                    else {"kind": "text", "excerpt": data.decode("utf-8", "replace")[:800]})

    (folder / "card.json").write_text(json.dumps(card, ensure_ascii=False, indent=1), encoding="utf-8")
    return card


def _fmt_size(n: int) -> str:
    """字节数 → 人读的 B / KB / MB。"""
    if n >= 1048576:
        return "%.1f MB" % (n / 1048576.0)
    if n >= 1024:
        return "%.1f KB" % (n / 1024.0)
    return "%d B" % n


def render_card(card: dict) -> str:
    """把卡片渲染成进 prompt 的文本。控制在 400 token 上下。"""
    lines = ["【用户上传的文件】",
             "file_id：%s   ← 以后翻页(read_upload)时照抄这一串，**不是**文件名"
             % card.get("file_id", "?")]
    lines.append("文件名：%s ｜ %s ｜ %s"
                 % (card.get("name", "?"), _fmt_size(card.get("size", 0)),
                    card.get("kind", "?")))
    if card.get("kind") == "table":
        if card.get("sheets") and len(card["sheets"]) > 1:
            lines.append("工作表：%d 个（主表「%s」%s 行）"
                         % (len(card["sheets"]), card.get("sheet") or "?", card.get("rows")))
        extra = []
        if card.get("encoding"):
            extra.append("编码 " + card["encoding"])
        if card.get("delimiter"):
            extra.append("分隔符 " + repr(card["delimiter"]))
        lines.append("规模：%s 行 × %s 列（类型/缺失率基于前 %s 行）%s"
                     % (card.get("rows"), card.get("cols"), card.get("sampled"),
                        ("；" + "，".join(extra)) if extra else ""))
        cols = card.get("columns", [])
        shown = cols[:MAX_COLS]
        try:
            total_cols = int(card.get("cols") or 0)
        except (TypeError, ValueError):
            total_cols = len(shown)
        hidden = max(total_cols - len(shown), 0)
        lines.append("列：" + " / ".join("%s(%s%s)" % (
            c["name"], c["type"],
            ", 缺失%.1f%%" % c["missing"] if c.get("missing") else "") for c in shown)
            + ("（还有 %d 列未展示）" % hidden if hidden else ""))
        if card.get("preview"):
            lines.append("前 %d 行：" % len(card["preview"]))
            for row in card["preview"]:
                lines.append("| " + " | ".join(row) + " |")
        if card.get("csv_path"):
            n_csv = len((card.get("landing") or {}).get("files") or [])
            lines.append("已转 CSV：data.csv（UTF-8 / 逗号 / 单表头%s）"
                         % ("；共 %d 个 CSV，分别对应各工作表" % n_csv if n_csv > 1 else ""))
    elif card.get("kind") == "netcdf":
        lines.append("维度：" + "，".join("%s=%d" % (k, v) for k, v in card.get("dims", {}).items()))
        vars_ = card.get("variables", [])
        lines.append("变量：" + "；".join("%s(%s) %s%s" % (
            v["name"], v["dtype"], "×".join(map(str, v["shape"])),
            (" [" + v["units"] + "]") if v.get("units") else "") for v in vars_))
    elif card.get("kind") in ("pdf", "docx", "text"):
        if card.get("pages"):
            lines.append("页数：%d" % card["pages"])
        if card.get("paragraphs"):
            lines.append("段落数：%d" % card["paragraphs"])
        if card.get("excerpt"):
            lines.append("开头摘录：\n" + card["excerpt"])
    if card.get("note"):
        lines.append("说明：" + card["note"])
    if card.get("landing_error"):
        lines.append("CSV 落地失败：" + str(card["landing_error"]))
    return "\n".join(lines)
# ---------------------------------------------------------------- 按行读取（翻页 / 筛行共用）
MAX_PAGE_ROWS = 200          # 一次最多给 200 行：再多就等着把上下文撑爆


def _card_path(card: dict) -> Path:
    """卡片里记的落盘路径。两道检查：还在不在、是不是在上传目录里。"""
    if not card.get("path") or not Path(card["path"]).exists():
        raise ValueError("这个文件已经不在磁盘上了（可能被清理），请让用户重新上传")
    path = Path(card["path"])
    try:
        path.resolve().relative_to(UPLOAD_ROOT.resolve())
    except Exception:
        raise ValueError("文件路径不在上传目录里，拒绝读取")
    return path


def _table_source(card: dict):
    """返回 (header, rows_iter)。

    ★ 为什么抽成一份：read_slice 和 filter_rows 都要"按行读一遍 CSV/Excel/JSON"。
      各写一份的话，哪天编码或分隔符的取法改了，必然只改一处 —— 那正是本项目
      反复吃过的"两份实现必然漂移"。
    ★ 生成器自己负责关文件句柄：调用方提前 break 时必须调 it.close()，
      否则 50MB 的文件句柄会一直挂着（Windows 上还会锁住文件删不掉）。
    """
    if card.get("kind") != "table":
        raise ValueError("这个文件是 %s，只能看结构/摘录，不支持按行读取" % card.get("kind"))

    path = _card_path(card)
    ext = str(card.get("ext", "")).lower()

    if ext in (".xlsx", ".xls"):
        import pandas as pd
        sheet = card.get("sheet") or 0
        df = pd.read_excel(path, sheet_name=sheet, header=None, dtype=str,
                           keep_default_na=False)
        if not len(df):
            return [], iter(())
        header = [("" if v is None else str(v))[:MAX_CELL] for v in df.iloc[0].tolist()]
        data = df.iloc[1:].values.tolist()

        def gen_excel():
            """把 DataFrame 的数据行逐行 yield（表头已单独返回）。"""
            for r in data:
                yield [("" if v is None else str(v)) for v in r]
        return header, gen_excel()

    if ext in (".json", ".jsonl"):
        import json as _json
        enc = card.get("encoding") or "utf-8"
        if ext == ".json":
            data = _json.loads(path.read_text(encoding=enc, errors="replace"))
            data = data if isinstance(data, list) else []
        else:
            data = []
            with path.open("r", encoding=enc, errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data.append(_json.loads(line))
        if not data or not isinstance(data[0], dict):
            return [], iter(())
        keys, seen = [], set()
        for d in data:
            if not isinstance(d, dict):
                continue
            for k in d:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        header = keys

        def gen_json():
            """按表头顺序从 dict 取值，缺键填空串。"""
            for d in data:
                if not isinstance(d, dict):
                    continue
                yield [str(d.get(k, "")) for k in header]
        return header, gen_json()

    enc = card.get("encoding") or "utf-8"
    sep = card.get("delimiter") or ","
    if len(sep) != 1:
        sep = ","
    f = path.open("r", encoding=enc, errors="replace", newline="")
    reader = csv.reader(f, delimiter=sep)
    header = [(v or "")[:MAX_CELL] for v in next(reader, [])]

    def gen_csv():
        """透传 csv.reader 的行；finally 关文件句柄，防止调用方提前 break 时泄漏。"""
        try:
            for row in reader:
                yield row
        finally:
            f.close()
    return header, gen_csv()


def _clip(v):
    """单元格压成单行表格文本：竖线转义、换行压空格、截 200 字符。"""
    return str(v).replace("|", "\\|").replace("\n", " ")[:200]


def read_slice(card: dict, offset=0, limit=50) -> str:
    """按行读一段。offset/limit 由模型给，这里全做夹紧（模型给什么都不能照单全收）。"""
    def _int(v, default):
        """容错转 int，失败时用默认值（模型可能传 'abc' 这种）。"""
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    offset = max(0, _int(offset, 0))
    limit = max(1, min(_int(limit, 50), MAX_PAGE_ROWS))

    header, it = _table_source(card)
    rows = []
    try:
        for i, row in enumerate(it):
            if i < offset:
                continue
            if len(rows) >= limit:
                break
            rows.append(row)
    finally:
        close = getattr(it, "close", None)
        if close:
            close()

    total = card.get("rows")
    if not rows:
        return ("【%s】第 %d 行起没有数据了（文件共 %s 行）。"
                % (card.get("name"), offset + 1, total))

    lines = ["【%s 第 %d–%d 行】共 %s 行 × %s 列"
             % (card.get("name"), offset + 1, offset + len(rows), total, card.get("cols"))]
    lines.append("| " + " | ".join(header) + " |")
    for r in rows:
        lines.append("| " + " | ".join(_clip(v) for v in r) + " |")
    remaining = (total - offset - len(rows)) if isinstance(total, int) else "?"
    if remaining != 0:
        lines.append("（还没读的部分：offset=%d，剩余约 %s 行）" % (offset + len(rows), remaining))
    return "\n".join(lines)


def filter_rows(card: dict, column, value, limit=50) -> str:
    """按某一列的值筛行。

    匹配规则**只有一条，且写在输出里**：
      · 这一列是数字、且 value 也能当数字读 → 按**数值相等**比（"4500" 命中 "4500.0"）
      · 其余情况 → 按**包含**比（不分大小写）
    不做"精确匹配不到就退回包含匹配"那种兜底 —— 那会让"没找到"和"找到了别的"
    长得一样，是这类功能最容易骗人的地方。
    """
    def _int(v, default):
        """容错转 int，失败时用默认值。"""
        try:
            return int(v)
        except (TypeError, ValueError):
            return default

    limit = max(1, min(_int(limit, 50), MAX_PAGE_ROWS))
    col = str(column or "").strip()
    needle = str(value if value is not None else "").strip()
    if not col:
        raise ValueError("column 不能为空：要写列名，列名见文件卡上的『列：』那一行")
    if needle == "":
        raise ValueError("value 不能为空：要筛什么值")

    header, it = _table_source(card)
    names = [str(h).strip() for h in header]
    idx = names.index(col) if col in names else -1
    if idx < 0:
        low = [n.lower() for n in names]
        idx = low.index(col.lower()) if col.lower() in low else -1
    if idx < 0:
        raise ValueError("没有这一列：%s。现有列：%s" % (col, "、".join(names[:20])))

    col_type = ""
    for c in card.get("columns") or []:
        if str(c.get("name", "")).strip() == names[idx]:
            col_type = str(c.get("type", ""))
            break

    num_target = None
    if col_type in ("int", "float"):
        try:
            num_target = float(needle.replace(",", ""))
        except ValueError:
            num_target = None
    mode = "数值相等" if num_target is not None else "包含"

    matched, total = [], 0
    try:
        for i, row in enumerate(it):
            cell = row[idx] if idx < len(row) else ""
            if num_target is not None:
                try:
                    hit = float(str(cell).replace(",", "")) == num_target
                except ValueError:
                    hit = False
            else:
                hit = needle.lower() in str(cell).lower()
            if hit:
                total += 1
                if len(matched) < limit:
                    matched.append((i + 1, row))
    finally:
        close = getattr(it, "close", None)
        if close:
            close()

    head = "【%s 中「%s」按%s匹配「%s」】命中 %d 行" % (
        card.get("name"), names[idx], mode, needle, total)
    if not matched:
        return head + "（一行都没有。换个值试试，或者确认列名对不对）"
    lines = [head + "，下面是前 %d 行（行号 = 数据行号，可直接用 read_upload 精确翻到）"
             % len(matched)]
    lines.append("| 行号 | " + " | ".join(header) + " |")
    for rowno, r in matched:
        lines.append("| %d | %s |" % (rowno, " | ".join(_clip(v) for v in r)))
    if total > len(matched):
        lines.append("（只给了前 %d 条，共 %d 条；要更多就缩小条件）" % (len(matched), total))
    return "\n".join(lines)
