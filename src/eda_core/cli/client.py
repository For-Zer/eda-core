"""Thin, reliable Python wrapper around the JLCEDA Pro / EasyEDA Pro CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class EdaCliError(RuntimeError):
    """Raised when a CLI command returns ok=false or exits abnormally."""

    def __init__(self, message: str, code: str | None = None, raw: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.raw = raw or {}


@dataclass
class EdaCliClient:
    """Drives `lceda-pro` / `easyeda-pro` with envelope `ok` checking and session lifecycle."""

    executable: str = "lceda-pro"
    default_timeout_s: float = 60.0
    _opened_sessions: list[str] = field(default_factory=list, init=False, repr=False)

    @classmethod
    def detect(cls, preferred: str | None = None) -> "EdaCliClient":
        """Locate the installed CLI executable (prefers PATH, falls back to common locations)."""
        if preferred and Path(preferred).exists():
            return cls(executable=str(Path(preferred)).replace("\\", "/"))
        for cmd in ("lceda-pro", "easyeda-pro"):
            found = shutil.which(cmd)
            if found:
                return cls(executable=found.replace("\\", "/"))
        for candidate in (
            "D:/lceda-pro/lceda-pro.exe",
            "C:/Program Files/lceda-pro/lceda-pro.exe",
            "C:/Program Files/easyeda-pro/easyeda-pro.exe",
        ):
            if Path(candidate).exists():
                return cls(executable=candidate)
        raise FileNotFoundError("Could not locate lceda-pro or easyeda-pro CLI executable.")

    def run_raw(self, args: list[str], timeout_s: float | None = None) -> dict[str, Any]:
        """Run a CLI command and parse its JSON response envelope."""
        proc = subprocess.run(
            [self.executable, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s or self.default_timeout_s,
        )
        stdout = (proc.stdout or "").strip()
        if not stdout:
            raise EdaCliError(
                f"Empty stdout from CLI (rc={proc.returncode}): {proc.stderr.strip()}",
                code="EMPTY_STDOUT",
            )
        try:
            data = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise EdaCliError(
                f"Non-JSON stdout from CLI (rc={proc.returncode}): {stdout[:400]}",
                code="INVALID_JSON",
            ) from exc
        if not data.get("ok", False):
            err = data.get("error") or {}
            raise EdaCliError(
                f"CLI error [{err.get('code')}]: {err.get('message')}",
                code=err.get("code"),
                raw=data,
            )
        return data

    def doctor(self) -> dict[str, Any]:
        return self.run_raw(["doctor"])["value"]

    def mode_query(self) -> dict[str, Any]:
        return self.run_raw(["mode", "query"])["value"]

    def session_list(self) -> list[dict[str, Any]]:
        return self.run_raw(["session", "list"])["value"]

    def doc_api(self, class_name: str, method_name: str | None = None) -> dict[str, Any]:
        args = ["doc", "api", "--class-name", class_name]
        if method_name:
            args += ["--method-name", method_name]
        return self.run_raw(args)["value"]

    def open_session(self, path: str | None = None, headless: bool = True) -> dict[str, Any]:
        args = ["open", "--headless", "true" if headless else "false"]
        if path:
            args += ["--path", path.replace("\\", "/")]
        value = self.run_raw(args)["value"]
        sid = value.get("sessionId")
        if sid:
            self._opened_sessions.append(sid)
        return value

    def close_session(self, session_id: str, destroy: bool = True) -> dict[str, Any]:
        args = ["session", "close", "--session", session_id]
        if destroy:
            args.append("--destroy")
        res = self.run_raw(args)["value"]
        if session_id in self._opened_sessions:
            self._opened_sessions.remove(session_id)
        return res

    def invoke(
        self,
        session_id: str,
        code: str,
        args: dict[str, Any] | None = None,
        timeout_ms: int = 60000,
    ) -> Any:
        """Execute async JS code inside a session via a temp --code-file (avoids 32KB cmdline limit)."""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".js", encoding="utf-8", delete=False
            ) as f:
                f.write(code)
                tmp_path = f.name
            cmd = [
                "invoke",
                "--session",
                session_id,
                "--timeout",
                str(timeout_ms),
                "--code-file",
                tmp_path.replace("\\", "/"),
            ]
            if args is not None:
                cmd += ["--args", json.dumps(args, ensure_ascii=False)]
            return self.run_raw(cmd, timeout_s=max(self.default_timeout_s, timeout_ms / 1000.0 + 15.0))["value"]
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def close_all_opened(self) -> None:
        for sid in list(self._opened_sessions):
            try:
                self.close_session(sid, destroy=True)
            except EdaCliError:
                pass
