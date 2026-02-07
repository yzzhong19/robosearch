"""
Dataset download manager for DROID search engine.

This module intentionally does not run any download work at import time.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
from datetime import datetime, UTC
from pathlib import Path
from typing import Dict

import config


class DroidDownloader:
    """Manage dataset download status and background transfer."""

    def __init__(self):
        self.status_file = config.DATA_DIR / "download_status.json"
        self._lock = threading.Lock()
        self._ensure_status_file()

    def _ensure_status_file(self) -> None:
        if not self.status_file.exists():
            self._write_status(
                {
                    "status": "not_started",
                    "mode": None,
                    "message": "Download not started",
                    "updated_at": self._now_iso(),
                }
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(UTC).isoformat()

    def _write_status(self, payload: Dict) -> None:
        with self._lock:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.status_file, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)

    def get_status(self) -> Dict:
        self._ensure_status_file()
        try:
            with open(self.status_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"status": "error", "message": "Unable to read download status"}

    def is_dataset_available(self) -> bool:
        # The dataset is considered available if the configured dataset dir contains files.
        if not config.DATASET_DIR.exists():
            return False
        return any(config.DATASET_DIR.rglob("*"))

    def start_download(self, mode: str = "sample") -> Dict:
        mode = (mode or "sample").strip().lower()
        if mode not in {"sample", "full"}:
            return {"success": False, "error": f"Unsupported mode: {mode}"}

        current_status = self.get_status()
        if current_status.get("status") == "downloading":
            return {"success": False, "error": "A download is already in progress"}

        if shutil.which("gsutil") is None:
            self._write_status(
                {
                    "status": "error",
                    "mode": mode,
                    "message": "gsutil not found. Install Google Cloud SDK or gsutil first.",
                    "updated_at": self._now_iso(),
                }
            )
            return {
                "success": False,
                "error": "gsutil not found. Install Google Cloud SDK or gsutil.",
            }

        source_path = config.DROID_SAMPLE_PATH if mode == "sample" else config.DROID_FULL_PATH
        self._write_status(
            {
                "status": "downloading",
                "mode": mode,
                "source": source_path,
                "target": str(config.DATASET_DIR),
                "message": f"Download started ({mode})",
                "updated_at": self._now_iso(),
            }
        )

        worker = threading.Thread(
            target=self._run_download,
            args=(mode, source_path, config.DATASET_DIR),
            daemon=True,
        )
        worker.start()
        return {"success": True, "message": f"Download started in {mode} mode"}

    def _run_download(self, mode: str, source_path: str, target_dir: Path) -> None:
        command = ["gsutil", "-m", "cp", "-r", source_path, str(target_dir)]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=config.DOWNLOAD_TIMEOUT,
            )
            if proc.returncode == 0:
                self._write_status(
                    {
                        "status": "completed",
                        "mode": mode,
                        "source": source_path,
                        "target": str(target_dir),
                        "message": "Download completed successfully",
                        "updated_at": self._now_iso(),
                    }
                )
                return

            stderr = (proc.stderr or "").strip()[:1000]
            self._write_status(
                {
                    "status": "error",
                    "mode": mode,
                    "source": source_path,
                    "target": str(target_dir),
                    "message": f"Download failed: {stderr or 'unknown error'}",
                    "updated_at": self._now_iso(),
                }
            )
        except subprocess.TimeoutExpired:
            self._write_status(
                {
                    "status": "error",
                    "mode": mode,
                    "source": source_path,
                    "target": str(target_dir),
                    "message": "Download timed out",
                    "updated_at": self._now_iso(),
                }
            )
        except Exception as exc:
            self._write_status(
                {
                    "status": "error",
                    "mode": mode,
                    "source": source_path,
                    "target": str(target_dir),
                    "message": f"Unexpected download error: {exc}",
                    "updated_at": self._now_iso(),
                }
            )


def main():
    """Small CLI for manual testing."""
    import argparse

    parser = argparse.ArgumentParser(description="DROID dataset downloader")
    parser.add_argument("command", choices=["status", "download"])
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    args = parser.parse_args()

    downloader = DroidDownloader()
    if args.command == "status":
        print(json.dumps(downloader.get_status(), indent=2))
        return

    result = downloader.start_download(mode=args.mode)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
