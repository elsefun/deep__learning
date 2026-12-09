# -*- coding: utf-8 -*-
"""test_upload.py —— 上传文件这条链路的尺子。

量四件事，缺一条这条路就不算通：
  1. 解析器：GBK / 前导 0 / 缺失率 / 类型（这是"文件卡"的内容）
  2. 存储：按会话挂载、上限、渲染（这是"每轮都能拿到"的前提）
  3. 注入：文件卡真的进了 system prompt（这是模型"看得见"的唯一证据）
  4. 接线：main_web 的端点真的把 upload_store.render 的结果交给了循环

为什么单独一个文件：这条链路不依赖 Milvus / 模型 / 网络，纯粹是"字节 → 卡 → 提示词"，
所以它可以秒级跑完，应该进每次改动的回归。
"""
import csv
import io
import shutil
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

from bigdata import file_reader
from core import upload_store

_OK, _FAIL = [], []


def check(name, cond, detail=None):
    (_OK if cond else _FAIL).append(name)
    print(("  [OK]   " if cond else "  [FAIL] ") + name
          + ("" if cond or detail is None else "   <<< %r" % (detail,)))


UID = "test_upload_uid"
SID = "test_upload_sid"


def make_csv(path, encoding="gbk"):
    with open(path, "w", encoding=encoding, newline="") as f:
        w = csv.writer(f)
        w.writerow(["船舶编号", "港口", "日期", "渔获量"])
        for i in range(200):
            w.writerow(["000%03d" % i, "舟山", "2023-01-%02d" % (i % 28 + 1),
                        "" if i % 10 == 0 else "%d.5" % i])


print("=== 1. 解析器 ===")
tmp = Path(tempfile.mkdtemp())
try:
    p1 = tmp / "a.csv"
    make_csv(p1)
    card = file_reader.store_upload(UID, "渔获.csv", p1.read_bytes())
    cols = {c["name"]: c for c in card["columns"]}
    check("GBK 编码被认出来（不是乱码）", card.get("encoding") in ("gb18030", "gbk"), card.get("encoding"))
    check("行数/列数正确", card["rows"] == 200 and card["cols"] == 4, (card["rows"], card["cols"]))
    check("前导 0 的编号没被当数字（否则 join 全错）", cols["船舶编号"]["type"] == "id(文本)", cols["船舶编号"])
    check("日期被认成 date", cols["日期"]["type"] == "date", cols["日期"])
    check("缺失率算对（每 10 行缺 1 行 → 10%）", abs(cols["渔获量"]["missing"] - 10.0) < 0.6,
          cols["渔获量"])
    check("预览只给 5 行（不是把全表塞进 prompt）", len(card["preview"]) == 5, len(card["preview"]))

    text = file_reader.render_card(card)
    check("卡片带 file_id（单独一行，标了「不是文件名」）", "file_id：" in text and "不是" in text)
    check("卡片带列名", "船舶编号" in text)
    check("卡片不长（< 1200 字符）", len(text) < 1200, len(text))

    try:
        file_reader.store_upload(UID, "x.exe", b"MZ")
        check("非法扩展名被拒", False)
    except ValueError as e:
        check("非法扩展名被拒", "不支持的文件类型" in str(e), e)

    try:
        file_reader.store_upload(UID, "x.csv", b"")
        check("空文件被拒", False)
    except ValueError as e:
        check("空文件被拒", "空" in str(e), e)

    print("=== 2. 存储 ===")
    upload_store.clear(UID, SID)
    upload_store.add(UID, SID, card)
    check("挂上之后能列出来", len(upload_store.list_cards(UID, SID)) == 1)
    check("render 出来就是卡片正文", "船舶编号" in upload_store.render(UID, SID))
    check("brief 是一行摘要", "渔获.csv" in upload_store.brief(UID, SID))

    for i in range(upload_store.MAX_FILES - 1):
        c2 = dict(card); c2["file_id"] = "extra%d" % i
        upload_store.add(UID, SID, c2)
    check("上限内能挂满", len(upload_store.list_cards(UID, SID)) == upload_store.MAX_FILES)
    try:
        upload_store.add(UID, SID, {"file_id": "overflow"})
        check("超过上限被拒", False)
    except ValueError as e:
        check("超过上限被拒", "最多挂" in str(e), e)

    check("按 file_id 删除", upload_store.remove(UID, SID, "extra0")
          and len(upload_store.list_cards(UID, SID)) == upload_store.MAX_FILES - 1)
    check("删不存在的返回 False", upload_store.remove(UID, SID, "nope") is False)
    upload_store.clear(UID, SID)
    check("清空之后 render 是空串（空串 = 整段不出现）", upload_store.render(UID, SID) == "")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(upload_store.STORE_ROOT / UID, ignore_errors=True)

print("=== 2b. 翻页 read_upload ===")
tmp2 = Path(tempfile.mkdtemp())
try:
    p2 = tmp2 / "big.csv"
    make_csv(p2)
    card2 = file_reader.store_upload(UID, "big.csv", p2.read_bytes())
    upload_store.add(UID, SID, card2)

    got = upload_store.read_slice(card2["file_id"], 0, 5)
    check("offset=0/limit=5 → 第 1–5 行", "第 1–5 行" in got, got[:80])
    check("翻出来的行数正好 5", got.count("\n|") - 1 == 5, got)

    got = upload_store.read_slice(card2["file_id"], 50, 3)
    check("offset=50 → 第 51–53 行", "第 51–53 行" in got, got[:80])

    got = upload_store.read_slice(card2["file_id"], 0, 9999)
    check("limit 被夹到 200（不能一句话把全表拉进来）", "第 1–200 行" in got, got[:60])

    got = upload_store.read_slice(card2["file_id"], 100000, 5)
    check("越界 → 明确说没有数据了", "没有数据了" in got, got[:80])

    try:
        upload_store.read_slice("nope", 0, 5)
        check("错的 file_id 被拒", False)
    except ValueError as e:
        check("错的 file_id 被拒", "没有这个 file_id" in str(e), e)

    p3 = tmp2 / "note.md"
    p3.write_text("# 标题\n正文", encoding="utf-8")
    card3 = file_reader.store_upload(UID, "note.md", p3.read_bytes())
    upload_store.add(UID, SID, card3)
    try:
        upload_store.read_slice(card3["file_id"], 0, 5)
        check("非表格文件不能翻页（只能看结构）", False)
    except ValueError as e:
        check("非表格文件不能翻页（只能看结构）", "不支持按行读取" in str(e), e)
finally:
    shutil.rmtree(tmp2, ignore_errors=True)
    shutil.rmtree(upload_store.STORE_ROOT / UID, ignore_errors=True)

print("=== 2c. 筛行 filter_upload ===")
tmp3 = Path(tempfile.mkdtemp())
try:
    p4 = tmp3 / "port.csv"
    with open(p4, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["港口", "货量吨"])
        for i in range(1, 301):
            port = "舟山" if i % 3 == 0 else ("宁波" if i % 3 == 1 else "青岛")
            w.writerow([port, str(i * 10)])
    card4 = file_reader.store_upload(UID, "port.csv", p4.read_bytes())
    upload_store.add(UID, SID, card4)
    fid = card4["file_id"]

    got = upload_store.filter_rows(fid, "港口", "舟山", 200)
    check("按文字列精确值筛：命中 100 行", "命中 100 行" in got, got.splitlines()[0])
    check("结果带行号（能接着 read_upload 翻）", "| 行号 |" in got, got.splitlines()[1])

    got = upload_store.filter_rows(fid, "港口", "青", 10)
    check("按包含筛：青 → 青岛", "命中 100 行" in got, got.splitlines()[0])
    check("limit 生效（只给 10 行）", got.count("\n| ") - 1 == 10, got.count("\n| "))

    got = upload_store.filter_rows(fid, "货量吨", "1500", 5)
    check("数字列按数值相等（1500 不会把 15000 也算进来）", "命中 1 行" in got, got.splitlines()[0])

    got = upload_store.filter_rows(fid, "货量吨", "1500.0", 5)
    check("1500.0 也能命中（数字不看写法）", "命中 1 行" in got, got.splitlines()[0])

    got = upload_store.filter_rows(fid, "港口", "不存在的港口", 5)
    check("一行都没有时明确说", "一行都没有" in got, got[:80])

    try:
        upload_store.filter_rows(fid, "没有这一列", "x", 5)
        check("列名写错被拒（并列出真实列名）", False)
    except ValueError as e:
        check("列名写错被拒（并列出真实列名）", "现有列" in str(e) and "港口" in str(e), e)

    try:
        upload_store.filter_rows(fid, "港口", "  ", 5)
        check("空 value 被拒", False)
    except ValueError as e:
        check("空 value 被拒", "不能为空" in str(e), e)
finally:
    shutil.rmtree(tmp3, ignore_errors=True)
    shutil.rmtree(upload_store.STORE_ROOT / UID, ignore_errors=True)

print("=== 3. 注入（system prompt）===")
from engines import Ocean_RAG_online as on

CARD = "【用户上传的文件 file_id=abc】\n文件名：渔获.csv ｜ 30 KB ｜ table"
sysmsg = on.rag_prompt("这个文件有多少行", "资料正文", [], files=CARD)[0]["content"]
check("rag_prompt 里出现了文件卡", CARD.splitlines()[1] in sysmsg)
check("文件卡在参考资料之前（它是事实，但不是「资料」）",
      sysmsg.index("渔获.csv") < sysmsg.index("资料正文"))
check("文件卡单独成块，没被并进「参考资料：」下面",
      "用户这次上传的文件" in sysmsg and "它不是知识库资料" in sysmsg)
check("空 files 时整段不出现", "用户这次上传的文件" not in
      on.rag_prompt("你好", "资料", [])[0]["content"])
check("chat_prompt 也收文件（direct_answer 那条路同样看得见）",
      "渔获.csv" in on.chat_prompt("你好", [], files=CARD)[0]["content"])

print("=== 4. 接线（main_web）===")
src = (BASE / "main_web.py").read_text(encoding="utf-8")
check("端点从 upload_store 取当前会话的文件", "upload_store.render(uid, sessions.current_sid(uid))" in src)
check("两条对话链路都把 files_text 交给了循环", src.count("files=files_text") == 2, src.count("files=files_text"))
check("agent_loop 把文件继续往下传", "files=files" in src)
check("路由知道文件 id（否则 read_upload 的 file_id 只能靠编）", "files_hint=files_hint" in src)
check("上传接口把『已转 CSV』回给前端", '"csv": bool(card.get("csv_path"))' in src)
check("刷新后文件列表也带 CSV 标记", '"csv": bool(c.get("csv_path"))' in src)
check("上传成功后自动提交大数据注册", "bigdata_jobs.start_for_card" in src)
check("上传响应带回 bigdata 任务状态", '"bigdata": bigdata' in src)
check("刷新文件列表也带 bigdata 状态", '"bigdata": _safe_bigdata_brief' in src)
html = (BASE / "web" / "index.html").read_text(encoding="utf-8")
check("前端文件卡显示 CSV 标记", "f.csv" in html and "CSV×" in html)

print("=== 5. 上传即转 CSV / Hive DDL ===")
tmp5 = Path(tempfile.mkdtemp())
try:
    p5 = tmp5 / "landing.csv"
    make_csv(p5)
    card5 = file_reader.store_upload(UID, "落地.csv", p5.read_bytes())
    upload_store.add(UID, SID, card5)

    csv5 = Path(card5["csv_path"])
    raw5 = csv5.read_bytes()
    text5 = raw5.decode("utf-8")
    check("上传后自动生成 data.csv", csv5.exists() and csv5.name == "data.csv", card5.get("csv_path"))
    check("CSV 是 UTF-8 无 BOM", not raw5.startswith(b"\xef\xbb\xbf"))
    check("CSV 用 LF 换行（Hive 不认 CRLF 行尾）", "\r" not in text5)
    check("CSV 行数 = 表头 + 200 行", len(text5.splitlines()) == 201, len(text5.splitlines()))
    check("CSV 表头保留中文列名", text5.splitlines()[0] == "船舶编号,港口,日期,渔获量",
          text5.splitlines()[0])

    ddl5 = file_reader.build_hive_ddl(card5)
    check("DDL 物理列是 c1..c4（中文列名不直接进 Hive 列名）",
          "`c1` string" in ddl5 and "`c4` string" in ddl5, ddl5[:120])
    check("DDL 是外部表 + OpenCSVSerde + 跳表头",
          "CREATE EXTERNAL TABLE" in ddl5 and "OpenCSVSerde" in ddl5
          and "skip.header.line.count" in ddl5)
    check("DDL 位置带 file_id", card5["file_id"] in ddl5)

    p6 = tmp5 / "big.csv"
    with open(p6, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["序号", "值"])
        for i in range(6000):
            w.writerow([str(i), str(i * 2)])
    card6 = file_reader.store_upload(UID, "big.csv", p6.read_bytes())
    csv6 = Path(card6["csv_path"]).read_text(encoding="utf-8")
    check("超过 5000 行时 rows 是真实行数（不是采样数）", card6["rows"] == 6000, card6["rows"])
    check("落地 CSV 也写全 6000 行", len(csv6.splitlines()) == 6001, len(csv6.splitlines()))

    from openpyxl import Workbook
    xp = tmp5 / "multi.xlsx"
    wb = Workbook()
    ws1 = wb.active
    ws1.title = "主表"
    ws1.append(["港口", "货量"])
    ws1.append(["舟山", 100])
    ws1.append(["宁波", 200])
    ws2 = wb.create_sheet("附表")
    ws2.append(["船名", "吨位"])
    ws2.append(["海鹰", 50])
    wb.save(xp)

    card7 = file_reader.store_upload(UID, "multi.xlsx", xp.read_bytes())
    folder7 = Path(card7["csv_path"]).parent
    check("Excel 读出所有工作表（不是只读第一个）",
          len(card7.get("sheets") or []) == 2, card7.get("sheets"))
    check("Excel 主表行数是真实数据行数", card7["rows"] == 2, card7["rows"])
    check("Excel 每个 sheet 都落地 CSV",
          Path(card7["csv_path"]).exists() and (folder7 / "data.sheet2.csv").exists())
    check("Excel 主表 CSV 行数正确",
          len(Path(card7["csv_path"]).read_text(encoding="utf-8").splitlines()) == 3)
    check("Excel 附表 CSV 行数正确",
          len((folder7 / "data.sheet2.csv").read_text(encoding="utf-8").splitlines()) == 2)
    ddl7 = file_reader.build_hive_ddl(card7)
    check("多 sheet DDL 生成两张外部表", ddl7.count("CREATE EXTERNAL TABLE") == 2, ddl7)
    check("多 sheet 的 DDL 各自用独立目录（否则主表会把附表也读进来）",
          ddl7.count("/s1'") == 1 and ddl7.count("/s2'") == 1, ddl7)

    pj = tmp5 / "rows.json"
    pj.write_text('[{"港口":"舟山","货量":1},{"港口":"宁波","货量":2,"备注":"x"}]',
                  encoding="utf-8")
    card8 = file_reader.store_upload(UID, "rows.json", pj.read_bytes())
    check("JSON 对象数组被拍平成 CSV（字段取并集）",
          card8["rows"] == 2 and card8["cols"] == 3, (card8.get("rows"), card8.get("cols")))
    check("JSON 落地 CSV 表头是并集",
          Path(card8["csv_path"]).read_text(encoding="utf-8").splitlines()[0] == "港口,货量,备注")
    check("JSON 并集字段进了文件卡", "备注" in [c["name"] for c in card8["columns"]],
          [c["name"] for c in card8["columns"]])
    rows8 = file_reader.read_slice(card8, 0, 5)
    check("JSON 翻页表头也是并集", "备注" in rows8.splitlines()[1], rows8.splitlines()[1])
    filtered8 = file_reader.filter_rows(card8, "备注", "x", 5)
    check("JSON 并集字段能筛行", "命中 1 行" in filtered8, filtered8.splitlines()[0])

    pbad = tmp5 / "bad.jsonl"
    pbad.write_text("\n".join(['{"a": %d}' % i for i in range(5)] + ["not json"]),
                    encoding="utf-8")
    try:
        file_reader.store_upload(UID, "bad.jsonl", pbad.read_bytes())
        check("坏 JSONL 在上传时被拒（不是 500）", False)
    except ValueError as e:
        check("坏 JSONL 在上传时被拒（不是 500）",
              "解析" in str(e) or "JSON" in str(e), e)

    badout = tmp5 / "badout"
    badout.mkdir()
    (badout / "data.csv").write_text("stale", encoding="utf-8")
    badcard = {"kind": "table", "ext": ".jsonl", "encoding": "utf-8",
               "path": str(pbad), "file_id": "badbadbadbad", "cols": 1}
    landed_bad = file_reader._to_csv(badcard, badout)
    check("转换失败要明确报错（不假装成功）",
          "转 CSV 失败" in str(landed_bad.get("landing_error", "")), landed_bad)
    check("转换失败会清掉半截 data.csv", not (badout / "data.csv").exists())

    pn = tmp5 / "note.md"
    pn.write_text("# 标题\n正文", encoding="utf-8")
    card9 = file_reader.store_upload(UID, "note.md", pn.read_bytes())
    check("文档类不转 CSV（走文本/RAG）", "csv_path" not in card9 and "landing" not in card9)

    try:
        file_reader.build_hive_ddl(card9)
        check("非表格文件生成 DDL 被拒", False)
    except ValueError as e:
        check("非表格文件生成 DDL 被拒", "只有表格类文件" in str(e), e)
finally:
    shutil.rmtree(tmp5, ignore_errors=True)
    shutil.rmtree(upload_store.STORE_ROOT / UID, ignore_errors=True)

print("\n" + "=" * 60)
if _FAIL:
    print("有 %d 项没过：" % len(_FAIL))
    for n in _FAIL:
        print("  - " + n)
    sys.exit(1)
print("全部通过（%d 项）" % len(_OK))
