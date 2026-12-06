#!/usr/bin/env python3
"""
Kaggle GPU Launcher for SecureFed-NIDS Central HQ
=================================================
Runs the entire Central HQ (Model API :8000 + Control Dashboard :8001) on
Kaggle's free GPU and exposes both ports via Cloudflare Quick Tunnels
(no account or API token required) so you can:
  1. Open the HQ Dashboard in your local browser.
  2. Connect your local Client Edge (:5000) to Kaggle's HQ Model API URL.

Usage inside a Kaggle Notebook (with Accelerator=GPU & Internet=On):
    !git clone https://github.com/jehad005/FedX-NIDS.git
    !python3 FedX-NIDS/scripts/kaggle_hq_launcher.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLOUDFLARED_BIN = Path("/tmp/cloudflared")
CLOUDFLARED_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
)
TRYCF_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def ensure_dependencies() -> None:
    """Install lightweight web dependencies if missing in Kaggle environment."""
    required = ["fastapi", "uvicorn", "jinja2", "multipart", "requests", "sklearn", "torch"]
    missing = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append("python-multipart" if mod == "multipart" else mod)
    if missing:
        print(f"[Kaggle Launcher] Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def ensure_cloudflared() -> Path:
    """Download cloudflared binary if not already available."""
    which = shutil.which("cloudflared")
    if which:
        return Path(which)
    if not CLOUDFLARED_BIN.exists():
        print("[Kaggle Launcher] Downloading cloudflared tunnel binary...")
        urllib.request.urlretrieve(CLOUDFLARED_URL, CLOUDFLARED_BIN)
        CLOUDFLARED_BIN.chmod(0o755)
    return CLOUDFLARED_BIN


def start_tunnel(cf_bin: Path, port: int, log_path: Path) -> tuple[subprocess.Popen, str]:
    """Start a Cloudflare Quick Tunnel for a local port and return (proc, public_url)."""
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        if log_path.exists():
            txt = log_path.read_text(encoding="utf-8", errors="ignore")
            m = TRYCF_RE.search(txt)
            if m:
                return proc, m.group(0)
        time.sleep(0.6)
    return proc, ""


def main() -> None:
    os.chdir(ROOT)
    ensure_dependencies()

    import torch
    if torch.cuda.is_available():
        print(f"[✓] Kaggle GPU Detected: {torch.cuda.get_device_name(0)} (CUDA ready!)")
    else:
        print("[!] Warning: CUDA GPU not detected. Enable Accelerator = GPU in Kaggle Notebook settings.")

    cf_bin = ensure_cloudflared()

    print("[Kaggle Launcher] Starting SecureFed-NIDS HQ (Ports 8000 & 8001)...")
    hq_proc = subprocess.Popen([sys.executable, str(ROOT / "start_hq.py")], cwd=str(ROOT))
    time.sleep(4)

    api_proc, api_url = start_tunnel(cf_bin, 8000, Path("/tmp/cf_8000.log"))
    ui_proc, ui_url = start_tunnel(cf_bin, 8001, Path("/tmp/cf_8001.log"))

    print("\n" + "=" * 76)
    print("  SECUREFED-NIDS HQ IS LIVE ON KAGGLE GPU!")
    print("=" * 76)
    print(f"  1. HQ Dashboard (Open in Browser)  : {ui_url or 'Check /tmp/cf_8001.log'}")
    print(f"  2. HQ Model API (Paste in Client)  : {api_url or 'Check /tmp/cf_8000.log'}")
    print("=" * 76)
    print("  -> On your local PC, run ./run_client.sh, open http://localhost:5000,")
    print("     go to Federated Sync (HQ), and set HQ URL to the Model API URL above.")
    print("  -> Keep this Kaggle cell running while using HQ.\n")

    try:
        hq_proc.wait()
    except KeyboardInterrupt:
        print("\n[Kaggle Launcher] Shutting down HQ and tunnels...")
    finally:
        for p in (api_proc, ui_proc, hq_proc):
            if p and p.poll() is None:
                p.terminate()


if __name__ == "__main__":
    main()
