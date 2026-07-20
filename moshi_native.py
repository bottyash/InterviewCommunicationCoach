"""
Native speech-to-speech via Kyutai's Moshi (moshi_mlx on Mac, or the
PyTorch/CUDA build on a GPU machine like the Victus).

Important architectural note: Moshi is a full-duplex streaming model -
it listens and speaks simultaneously over a persistent connection.
That doesn't fit Streamlit's request/response rerun model, so this
module does NOT try to pipe Moshi's audio through Streamlit widgets.

Instead: it launches Moshi's own local web server as a subprocess and
embeds it in an iframe. The user has the actual real-time conversation
there. Afterward, they paste the transcript back into the app so it can
go through the same analyze.py scoring pipeline as every other mode.

This is a real architectural seam, not a shortcut - worth stating
plainly in a submission rather than hiding it.
"""

import subprocess
import sys
import time
import socket

MOSHI_PORT = 8998
_moshi_process = None


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("localhost", port)) == 0


def start_moshi_server(mac: bool = True, quant: int = 4, timeout_seconds: int = 300) -> tuple[bool, str]:
    """
    Launches Moshi's local web UI as a background subprocess.
    mac=True uses the MLX build (Apple Silicon). mac=False uses the
    PyTorch/CUDA build (for the Victus / RTX 3050 - note the 3050's
    6GB VRAM is below Moshi's typical comfort zone, expect it to be
    slow or to need aggressive quantization).

    First run downloads several GB of model weights from Hugging Face,
    which can easily take minutes - that's the most common reason this
    looks "stuck," not a broken install. Default timeout is 5 minutes
    to account for that; subsequent runs (weights cached) start in
    seconds.

    Returns (success, message).
    """
    global _moshi_process

    if _port_open(MOSHI_PORT):
        return True, f"Moshi server already running on port {MOSHI_PORT}."

    # sys.executable, not "python" - guarantees we use the same venv
    # interpreter that has moshi_mlx installed, not whatever "python"
    # resolves to on PATH.
    try:
        if mac:
            cmd = [sys.executable, "-m", "moshi_mlx.local_web", "-q", str(quant)]
        else:
            cmd = [sys.executable, "-m", "moshi.server"]  # PyTorch/CUDA entrypoint

        _moshi_process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )

        waited = 0.0
        while waited < timeout_seconds:
            # If the process already died, stop waiting and surface why.
            exit_code = _moshi_process.poll()
            if exit_code is not None:
                stderr_output = _moshi_process.stderr.read()
                return False, (
                    f"Moshi process exited early (code {exit_code}).\n"
                    f"Command: {' '.join(cmd)}\n"
                    f"Error output:\n{stderr_output[-2000:] if stderr_output else '(none captured)'}"
                )

            if _port_open(MOSHI_PORT):
                return True, f"Moshi server started at http://localhost:{MOSHI_PORT}"

            time.sleep(1.0)
            waited += 1.0

        return False, (
            f"Moshi server did not come up within {timeout_seconds}s. "
            "If this is the first run, weights may still be downloading in the "
            "background terminal where Streamlit is running - check that terminal "
            "directly for download progress, then try again once it finishes."
        )

    except FileNotFoundError:
        return False, "Moshi not installed. Run: pip install moshi_mlx  (Mac)  or  pip install moshi  (CUDA)"
    except Exception as e:
        return False, f"Failed to start Moshi server: {e}"


def stop_moshi_server():
    global _moshi_process
    if _moshi_process is not None:
        _moshi_process.terminate()
        _moshi_process = None


def get_moshi_url() -> str:
    return f"http://localhost:{MOSHI_PORT}"