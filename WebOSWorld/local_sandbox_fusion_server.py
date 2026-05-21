#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


LANGUAGE_COMMANDS = {
    "python": [sys.executable],
    "python_gpu": [sys.executable],
    "bash": ["/bin/bash"],
}


def build_response(status: str, run_status: str, stdout: str, stderr: str, return_code: int, elapsed: float) -> dict:
    return {
        "status": status,
        "run_result": {
            "status": run_status,
            "stdout": stdout,
            "stderr": stderr,
            "return_code": return_code,
            "execution_time": elapsed,
        },
    }


def execute_payload(payload: dict) -> tuple[dict, int]:
    code = payload.get("code", "")
    stdin = payload.get("stdin")
    run_timeout = int(payload.get("run_timeout", 30))
    language = payload.get("language", "python")

    command_prefix = LANGUAGE_COMMANDS.get(language)
    if command_prefix is None:
        return (
            build_response(
                status="Failed",
                run_status="Error",
                stdout="",
                stderr=f"Unsupported language: {language}",
                return_code=1,
                elapsed=0.0,
            ),
            200,
        )

    suffix = ".py" if language in ("python", "python_gpu") else ".sh"
    fd, temp_path = tempfile.mkstemp(prefix="sandbox_", suffix=suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(code)

        if language == "bash":
            os.chmod(temp_path, 0o700)

        command = [*command_prefix, temp_path]
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                input=None if stdin is None else str(stdin),
                text=True,
                capture_output=True,
                timeout=run_timeout,
                check=False,
            )
            elapsed = time.perf_counter() - started
            status = "Success" if completed.returncode == 0 else "Failed"
            return (
                build_response(
                    status=status,
                    run_status="Finished",
                    stdout=completed.stdout,
                    stderr=completed.stderr,
                    return_code=completed.returncode,
                    elapsed=elapsed,
                ),
                200,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = time.perf_counter() - started
            return (
                build_response(
                    status="Failed",
                    run_status="TimeLimitExceeded",
                    stdout=exc.stdout or "",
                    stderr=exc.stderr or "",
                    return_code=124,
                    elapsed=elapsed,
                ),
                200,
            )
    except Exception as exc:
        return (
            build_response(
                status="SandboxError",
                run_status="Error",
                stdout="",
                stderr=str(exc),
                return_code=1,
                elapsed=0.0,
            ),
            200,
        )
    finally:
        try:
            Path(temp_path).unlink(missing_ok=True)
        except Exception:
            pass


class SandboxHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        if self.path != "/run_code":
            self.send_error(404)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(content_length)
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "invalid json"}).encode("utf-8"))
            return

        response, status_code = execute_payload(payload)
        encoded = json.dumps(response).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=38080)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), SandboxHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
