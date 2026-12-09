# -*- coding: utf-8 -*-
"""Regression tests for engines/hadoop_vm/pipeline_engine.

These tests validate generation, dependency order, zero-row rejection and
fail-fast behavior with a fake Hive executable. They do not prove Hive SQL
semantics; that still needs a VM smoke test.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

BASE = Path(__file__).resolve().parent.parent
ENGINE = BASE / "engines" / "hadoop_vm" / "pipeline_engine"
PREPARE = ENGINE / "toolbox" / "prepare_dataset.py"
RUNNER = ENGINE / "toolbox" / "pipeline_runner.py"
PY = sys.executable
sys.path.insert(0, str(ENGINE / "toolbox"))
from pipeline_lib import sql_quote
import hdfs_stage
import register_dataset


def _env(extra=None):
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    if extra:
        env.update(extra)
    return env


def _run(args, env=None):
    return subprocess.run(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        encoding="utf-8",
        errors="replace",
        env=_env(env),
    )


def _card(path, columns, files=None, rows=3, kind="table"):
    files = files or [{
        "csv": "data.csv", "sheet": "", "rows": rows,
        "cols": len(columns), "header": [c["name"] for c in columns],
    }]
    payload = {
        "file_id": "abc123def456",
        "name": "sales.csv",
        "kind": kind,
        "rows": rows,
        "cols": len(columns),
        "columns": columns,
        "landing": {"files": files, "hdfs": "/hdfs/ocean/landing/abc123def456"},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


class PipelineEngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pipeline_engine_"))
        self.card = self.tmp / "card.json"
        self.columns = [
            {"name": "order_id", "type": "id(文本)", "missing": 0.0},
            {"name": "city", "type": "str", "missing": 0.0},
            {"name": "order_date", "type": "date", "missing": 0.0},
            {"name": "amount", "type": "float", "missing": 0.0},
        ]
        _card(self.card, self.columns)
        result = self.prepare("test_sales", self.card)
        self.assertEqual(result.returncode, 0, result.stdout)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def prepare(self, dataset_id, card, extra=None):
        args = [PY, str(PREPARE), "--root", str(self.tmp),
                "--card", str(card), "--dataset-id", dataset_id]
        if extra:
            args.extend(extra)
        return _run(args)

    def runner(self, extra=None, env=None):
        args = [PY, str(RUNNER), "--root", str(self.tmp)] + (extra or [])
        return _run(args, env)

    def _fake_hive(self):
        fake = self.tmp / "fake_hive.py"
        fake.write_text(
            "import os, sys\n"
            "from pathlib import Path\n"
            "args = sys.argv[1:]\n"
            "sql = ''\n"
            "if '-f' in args:\n"
            "    sql = Path(args[args.index('-f') + 1]).name\n"
            "trace = os.environ.get('FAKE_HIVE_TRACE')\n"
            "if trace:\n"
            "    with open(trace, 'a', encoding='utf-8') as fh:\n"
            "        fh.write(('SQL:' + sql if sql else 'COUNT') + '\\n')\n"
            "if os.environ.get('FAKE_HIVE_FAIL_ON') == sql:\n"
            "    print('fake hive failure', file=sys.stderr)\n"
            "    sys.exit(7)\n"
            "if '-e' in args:\n"
            "    print(os.environ.get('FAKE_HIVE_COUNT', '42'))\n",
            encoding="utf-8",
        )
        return fake

    def _fake_env(self, trace, extra=None):
        fake = self._fake_hive()
        env = {
            "HIVE_BIN": '"%s" "%s"' % (PY, fake),
            "FAKE_HIVE_TRACE": str(trace),
            "PIPELINE_STREAM_HIVE": "0",
            "PIPELINE_VERIFY_ROWS": "1",
            "PIPELINE_MIN_ROWS": "1",
            "LOG_DIR": str(self.tmp / "logs"),
        }
        if extra:
            env.update(extra)
        return env

    def test_generated_files_and_validate(self):
        out = self.tmp / "datasets" / "test_sales"
        self.assertTrue((out / "dataset.json").is_file())
        self.assertTrue((out / "ods.sql").is_file())
        self.assertTrue((out / "dwd_normalize.sql").is_file())
        self.assertTrue((out / "dws_profile.sql").is_file())
        self.assertTrue((out / "ads_summary.sql").is_file())

        ods = (out / "ods.sql").read_text(encoding="utf-8")
        dwd = (out / "dwd_normalize.sql").read_text(encoding="utf-8")
        ads = (out / "ads_summary.sql").read_text(encoding="utf-8")
        self.assertIn("`c1` string", ods)
        self.assertIn("`c4` string", ods)
        self.assertIn("SERDEPROPERTIES ('separatorChar'=',')", ods)
        self.assertNotIn("quoteChar", ods)
        spec = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["hdfs_location"], "/hdfs/ocean/datasets/test_sales/ods")
        self.assertRegex(dwd, r"stack\(\s*4")
        self.assertIn("REGEXP_REPLACE(TRIM(raw_value), ',', '')", dwd)
        self.assertIn("RLIKE '^[0-9]{4}-[0-9]{2}$'", dwd)
        self.assertIn("RLIKE '^[0-9]{4}-[0-9]{2}-[0-9]{2}[ T].*$'", dwd)
        self.assertIn("$" + "{hivevar:ads_top_table}", ads)

        manifest = (self.tmp / "manifest.tsv").read_text(encoding="utf-8")
        self.assertEqual(manifest.count("test_sales\t"), 4)

        result = self.runner(["--validate"])
        self.assertEqual(result.returncode, 0, result.stdout)
        self.assertIn("OK test_sales", result.stdout)

    def test_dry_run_has_dependency_order(self):
        result = self.runner(["--dataset", "test_sales", "--dry-run"])
        self.assertEqual(result.returncode, 0, result.stdout)
        positions = [result.stdout.index(x) for x in
                     ("ods.raw", "dwd.normalize", "dws.profile", "ads.summary")]
        self.assertEqual(positions, sorted(positions))

    def test_fake_hive_executes_in_order_and_stops_on_failure(self):
        trace = self.tmp / "trace.txt"
        env = self._fake_env(trace)
        result = self.runner(["--dataset", "test_sales"], env)
        self.assertEqual(result.returncode, 0, result.stdout)
        steps = [line[4:] for line in trace.read_text(encoding="utf-8").splitlines()
                 if line.startswith("SQL:")]
        self.assertEqual(steps, ["ods.sql", "dwd_normalize.sql", "dws_profile.sql", "ads_summary.sql"])
        self.assertEqual(trace.read_text(encoding="utf-8").count("COUNT"), 4)

        trace.write_text("", encoding="utf-8")
        env = self._fake_env(trace, {"FAKE_HIVE_FAIL_ON": "dws_profile.sql"})
        result = self.runner(["--dataset", "test_sales"], env)
        self.assertNotEqual(result.returncode, 0)
        steps = [line[4:] for line in trace.read_text(encoding="utf-8").splitlines()
                 if line.startswith("SQL:")]
        self.assertEqual(steps, ["ods.sql", "dwd_normalize.sql", "dws_profile.sql"])
        self.assertNotIn("ads_summary.sql", steps)

    def test_zero_rows_is_failure(self):
        trace = self.tmp / "trace_zero.txt"
        env = self._fake_env(trace, {"FAKE_HIVE_COUNT": "0"})
        result = self.runner(["--dataset", "test_sales"], env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("低于最低要求", result.stdout)

    def test_multi_sheet_is_rejected(self):
        card = self.tmp / "multi.json"
        _card(card, self.columns, files=[
            {"csv": "data.csv", "sheet": "主表", "rows": 3, "cols": 4,
             "header": [c["name"] for c in self.columns]},
            {"csv": "data.sheet2.csv", "sheet": "附表", "rows": 2, "cols": 4,
             "header": [c["name"] for c in self.columns]},
        ])
        result = self.prepare("multi_sheet", card)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("多工作表", result.stdout)

    def test_sql_quote_escapes_quote_and_backslash(self):
        self.assertEqual(sql_quote("a'b\\c"), "'a''b\\\\c'")

    def test_hive_variable_placeholder_in_column_is_rejected(self):
        card = self.tmp / "placeholder.json"
        cols = [dict(x) for x in self.columns]
        cols[0]["name"] = "${hivevar:top_n}"
        _card(card, cols)
        result = self.prepare("placeholder", card)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Hive 变量占位符", result.stdout)

    def test_illegal_dataset_id_is_rejected_before_path_use(self):
        result = self.prepare("../escape", self.card)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("dataset_id", result.stdout)

    def test_duplicate_columns_are_rejected(self):
        card = self.tmp / "dup.json"
        cols = [dict(x) for x in self.columns]
        cols[1]["name"] = cols[0]["name"]
        _card(card, cols)
        result = self.prepare("dup_cols", card)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("列名重复", result.stdout)

    def test_shell_syntax(self):
        candidates = [r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")]
        bash = next((p for p in candidates if p and Path(p).is_file()), None)
        if not bash:
            self.skipTest("bash not available")
        result = _run([bash, "--noprofile", "--norc", "-n", str(ENGINE / "run_pipeline.sh")])
        self.assertEqual(result.returncode, 0, result.stdout)


class HdfsStageTest(unittest.TestCase):
    """Unit tests for the SFTP/HDFS boundary, without a real VM."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hdfs_stage_"))
        self.landing = self.tmp / "landing"
        self.landing.mkdir()
        self.csv = self.landing / "data.csv"
        self.csv.write_text(
            "order_id,city,order_date,amount\n"
            "0001,Shanghai,2024-01-01,12.5\n"
            "0002,Beijing,2024-02-01,7.5\n"
            "0003,Chengdu,2024-03-01,9.0\n",
            encoding="utf-8",
        )
        self.card = self.tmp / "card.json"
        payload = {
            "file_id": "abc123def456",
            "name": "sales.csv",
            "kind": "table",
            "rows": 3,
            "cols": 4,
            "columns": [
                {"name": "order_id", "type": "id(文本)", "missing": 0.0},
                {"name": "city", "type": "str", "missing": 0.0},
                {"name": "order_date", "type": "date", "missing": 0.0},
                {"name": "amount", "type": "float", "missing": 0.0},
            ],
            "landing": {
                "dir": str(self.landing),
                "files": [{"csv": "data.csv", "sheet": "", "rows": 3, "cols": 4,
                           "header": ["order_id", "city", "order_date", "amount"]}],
            },
        }
        self.card.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fake_remote(self, size, commands):
        def fake(parts, log_path=None, stream=False):
            commands.append(list(parts))
            if "-stat" in parts:
                return 0, str(size) + "\n"
            return 0, ""
        return fake

    def _fake_sftp(self):
        class FakeSFTP:
            def __init__(self):
                self.puts = []
                self.sizes = {}
            def put(self, local, remote, callback=None):
                self.puts.append((local, remote))
                self.sizes[remote] = Path(local).stat().st_size
                if callback:
                    callback(self.sizes[remote], self.sizes[remote])
            def stat(self, remote):
                return SimpleNamespace(st_size=self.sizes[remote])
            def close(self):
                pass
        return FakeSFTP()

    def test_upload_puts_same_bytes_in_hdfs(self):
        sftp = self._fake_sftp()
        client = SimpleNamespace(open_sftp=lambda: sftp)
        commands = []
        with mock.patch.object(hdfs_stage._runner, "_ssh_client", return_value=client), \
             mock.patch.object(hdfs_stage._runner, "_remote_exec",
                               side_effect=self._fake_remote(self.csv.stat().st_size, commands)):
            meta = hdfs_stage.upload_csv_to_hdfs(
                self.card, "test_upload",
                hdfs_location="/hdfs/ocean/datasets/test_upload/ods",
                remote_upload_dir="/tmp/test_pipeline_upload",
            )
        self.assertEqual(meta["hdfs_file"], "/hdfs/ocean/datasets/test_upload/ods/data.csv")
        self.assertEqual(meta["bytes"], self.csv.stat().st_size)
        self.assertRegex(meta["sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(any("-put" in c and "data.csv" in c[-1] for c in commands))
        self.assertTrue(any("-test" in c for c in commands))
        self.assertTrue(any("-stat" in c for c in commands))
        self.assertEqual(sftp.puts[0][0], str(self.csv))
        self.assertTrue(sftp.puts[0][1].startswith("/tmp/test_pipeline_upload/"))

    def test_landing_csv_cannot_escape_directory(self):
        payload = json.loads(self.card.read_text(encoding="utf-8"))
        payload["landing"]["files"][0]["csv"] = "../outside.csv"
        self.card.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(hdfs_stage.PipelineError):
            hdfs_stage.local_csv_for_card(self.card)

    def test_register_upload_failure_writes_no_manifest(self):
        root = self.tmp / "engine"
        with mock.patch.object(register_dataset, "upload_csv_to_hdfs",
                               side_effect=hdfs_stage.PipelineError("upload failed")):
            with self.assertRaises(hdfs_stage.PipelineError):
                register_dataset.main([
                    "--root", str(root), "--card", str(self.card),
                    "--dataset-id", "upload_fail",
                ])
        self.assertFalse((root / "manifest.tsv").exists())
        self.assertFalse((root / "datasets" / "upload_fail").exists())

    def test_invalid_card_is_rejected_before_upload(self):
        payload = json.loads(self.card.read_text(encoding="utf-8"))
        payload["columns"][1]["name"] = payload["columns"][0]["name"]
        self.card.write_text(json.dumps(payload), encoding="utf-8")
        root = self.tmp / "engine"
        upload = mock.Mock()
        with mock.patch.object(register_dataset, "upload_csv_to_hdfs", upload):
            with self.assertRaises(hdfs_stage.PipelineError):
                register_dataset.main([
                    "--root", str(root), "--card", str(self.card),
                    "--dataset-id", "bad_card",
                ])
        upload.assert_not_called()

    def test_register_writes_manifest_after_upload(self):
        root = self.tmp / "engine"
        meta = {
            "hdfs_file": "/hdfs/ocean/datasets/ok_upload/ods/data.csv",
            "sha256": "0" * 64,
            "bytes": self.csv.stat().st_size,
        }
        with mock.patch.object(register_dataset, "upload_csv_to_hdfs", return_value=meta) as upload:
            result = register_dataset.main([
                "--root", str(root), "--card", str(self.card),
                "--dataset-id", "ok_upload",
            ])
        self.assertEqual(result, 0)
        upload.assert_called_once()
        self.assertTrue((root / "manifest.tsv").is_file())
        spec_path = root / "datasets" / "ok_upload" / "dataset.json"
        self.assertTrue(spec_path.is_file())
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        self.assertEqual(spec["upload"]["hdfs_file"], meta["hdfs_file"])
        self.assertEqual(spec["upload"]["sha256"], meta["sha256"])

    def test_hdfs_location_is_isolated_and_safe(self):
        self.assertEqual(
            hdfs_stage.hdfs_location_for("sales_2026", "/hdfs/ocean/datasets"),
            "/hdfs/ocean/datasets/sales_2026/ods",
        )
        with self.assertRaises(hdfs_stage.PipelineError):
            hdfs_stage.hdfs_location_for("../escape", "/hdfs/ocean/datasets")
        with self.assertRaises(hdfs_stage.PipelineError):
            hdfs_stage.hdfs_location_for("ok", "/hdfs/ocean/datasets;rm")


if __name__ == "__main__":
    unittest.main(verbosity=2)
