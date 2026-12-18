"""Start the local Streamlit dashboard and preserve setup diagnostics."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
from urllib.request import ProxyHandler, build_opener
import webbrowser

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "startup.log"
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def log(message):
    print(message, flush=True)
    with LOG.open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def run(command):
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as process:
        for line in process.stdout:
            log(line.rstrip())
        if process.wait():
            raise RuntimeError(f"Setup failed during {' '.join(map(str, command[1:3]))}. Check startup.log.")


def setup():
    check = [str(PYTHON), "-c", "import sys; assert (3,11) <= sys.version_info[:2] <= (3,14)"]
    try:
        ready = PYTHON.exists() and subprocess.run(check, capture_output=True).returncode == 0
    except OSError:
        ready = False
    if not ready:
        log("Creating the local Python environment...")
        run([sys.executable, "-m", "venv", str(ENV)])
    marker = ENV / "installed.txt"
    requirements = (ROOT / "requirements.txt").read_bytes()
    if ready and marker.exists() and marker.read_bytes() == requirements:
        probe = subprocess.run([str(PYTHON), "-c", "import streamlit, plotly, sklearn, onnxruntime, tokenizers, requests"], capture_output=True)
        if probe.returncode == 0:
            return
    log("Installing dashboard packages. Keep your internet connected during setup.")
    run([str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt"])
    run([str(PYTHON), "-c", "import streamlit, plotly, sklearn, onnxruntime, tokenizers, requests"])
    marker.write_bytes(requirements)


def serve(python):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [str(python), "-m", "streamlit", "run", "app.py", "--server.headless=true",
               "--server.address=127.0.0.1", f"--server.port={port}", "--browser.gatherUsageStats=false"]
    os.environ["MODELCLINIC_LOCAL"] = "1"
    log("Starting ModelClinic at " + url)
    opener = build_opener(ProxyHandler({}))
    with LOG.open("a", encoding="utf-8") as output:
        server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError("Dashboard exited during startup. See startup.log for the server error.")
                try:
                    with opener.open(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError("Server startup timed out. See startup.log.")
            log("Ready! Open " + url + " in your browser. Press Ctrl+C here to stop.")
            try:
                webbrowser.open(url)
            except (webbrowser.Error, OSError):
                log("Copy the link above into your browser.")
            return server.wait()
        finally:
            if server.poll() is None:
                server.terminate()
                server.wait()


if __name__ == "__main__":
    os.chdir(ROOT)
    try:
        log("Python " + sys.version.split()[0])
        setup()
        sys.exit(serve(PYTHON))
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception:
        log(traceback.format_exc())
        sys.exit(1)
