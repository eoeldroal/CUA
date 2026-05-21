from __future__ import annotations

import json
import os
import subprocess
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = ROOT / "WebOSWorld" / "search_r1_like" / "setup_search_r1_assets.sh"


def _write_executable(path: Path, content: str) -> None:
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    path.chmod(0o755)


def _make_fake_python(tmp_path: Path) -> tuple[Path, Path]:
    trace_file = tmp_path / "setup_trace.jsonl"
    stub = tmp_path / "python_stub.py"
    _write_executable(
        stub,
        f"""\
        #!/usr/bin/env python3
        import gzip
        import json
        import os
        import sys
        from pathlib import Path

        trace_path = Path({str(trace_file)!r})
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        argv = sys.argv[1:]
        stdin_payload = sys.stdin.read() if len(sys.argv) > 1 and sys.argv[1] == "-" else None
        with trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({{"argv": argv, "stdin": stdin_payload, "cwd": os.getcwd()}}) + "\\n")

        if argv and argv[0].endswith("preprocess_search_r1_dataset.py"):
            out_dir = Path(argv[argv.index("--local-dir") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "train.parquet").write_text("train", encoding="utf-8")
            (out_dir / "test.parquet").write_text("test", encoding="utf-8")
        elif argv and argv[0].endswith("download.py"):
            out_dir = Path(argv[argv.index("--save-path") + 1])
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "part_aa").write_bytes(b"chunk-a")
            (out_dir / "part_ab").write_bytes(b"chunk-b")
            with gzip.open(out_dir / "wiki-18.jsonl.gz", "wb") as fh:
                fh.write(b'{{"id": 1, "title": "doc"}}\\n')
        sys.exit(0)
        """,
    )
    return stub, trace_file


def _read_trace(trace_file: Path) -> list[dict]:
    return [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_setup_assets_script_orchestrates_models_dataset_and_retriever(tmp_path: Path):
    fake_python, trace_file = _make_fake_python(tmp_path)
    student_dir = tmp_path / "student"
    teacher_dir = tmp_path / "teacher"
    search_data_dir = tmp_path / "search_data"
    retriever_dir = tmp_path / "retriever"

    result = subprocess.run(
        ["bash", str(SETUP_SCRIPT)],
        cwd=str(ROOT),
        env={
            **os.environ,
            "PYTHON_BIN": str(fake_python),
            "STUDENT_MODEL_DIR": str(student_dir),
            "TEACHER_MODEL_DIR": str(teacher_dir),
            "SEARCH_DATA_DIR": str(search_data_dir),
            "RETRIEVER_DATA_DIR": str(retriever_dir),
        },
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    trace = _read_trace(trace_file)
    assert len(trace) == 3
    assert trace[0]["argv"] == ["-"]
    assert "snapshot_download" in trace[0]["stdin"]
    assert trace[1]["argv"][0].endswith("preprocess_search_r1_dataset.py")
    assert "--local-dir" in trace[1]["argv"]
    assert trace[2]["argv"][0].endswith("download.py")
    assert "--save-path" in trace[2]["argv"]
    assert trace[0]["cwd"] == str(ROOT)

    assert (search_data_dir / "train.parquet").read_text(encoding="utf-8") == "train"
    assert (search_data_dir / "test.parquet").read_text(encoding="utf-8") == "test"
    assert (retriever_dir / "e5_Flat.index").read_bytes() == b"chunk-achunk-b"
    assert (retriever_dir / "wiki-18.jsonl").read_text(encoding="utf-8") == '{"id": 1, "title": "doc"}\n'
    assert not (retriever_dir / "wiki-18.jsonl.gz").exists()


def test_setup_assets_script_fails_closed_when_python_bin_is_missing(tmp_path: Path):
    missing_python = tmp_path / "does_not_exist" / "python"
    result = subprocess.run(
        ["bash", str(SETUP_SCRIPT)],
        cwd=str(ROOT),
        env={
            **os.environ,
            "PYTHON_BIN": str(missing_python),
        },
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode != 0
    assert f"Expected PYTHON_BIN={missing_python}" in result.stderr
