"""
Fake News Detector - Unified Launcher
Starts both the Flask API backend and the React/Vite frontend
with a single command:  python start.py
"""

import subprocess
import sys
import os
import time
import webbrowser

# Fix Windows console encoding
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

ROOT = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(ROOT, "frontend")


def check_node_modules():
    """Install npm dependencies if they haven't been installed yet."""
    node_modules = os.path.join(FRONTEND_DIR, "node_modules")
    if not os.path.isdir(node_modules):
        print("\n[*] Installing frontend dependencies (first-time setup)...")
        subprocess.run(
            ["npm", "install"],
            cwd=FRONTEND_DIR,
            shell=True,
            check=True,
        )
        print("[OK] Frontend dependencies installed.\n")


def main():
    print("=" * 60)
    print("  FAKE NEWS DETECTOR - Unified Launcher")
    print("=" * 60)

    # 1 - Make sure frontend deps exist
    check_node_modules()

    processes = []

    try:
        # 2 - Start Flask API (port 5050)
        print("\n[*] Starting Flask API on http://localhost:5050 ...")
        api_proc = subprocess.Popen(
            [sys.executable, "api.py"],
            cwd=ROOT,
        )
        processes.append(api_proc)

        # Give Flask a moment to boot
        time.sleep(2)

        # 3 - Start Vite dev server (port 3000)
        print("[*] Starting React frontend on http://localhost:3000 ...")
        vite_proc = subprocess.Popen(
            ["npm", "run", "dev"],
            cwd=FRONTEND_DIR,
            shell=True,
        )
        processes.append(vite_proc)

        time.sleep(3)

        print("\n" + "=" * 60)
        print("  [OK] Everything is running!")
        print("  Web UI : http://localhost:3000")
        print("  API    : http://localhost:5050/api/health")
        print("  Press Ctrl+C to stop both servers")
        print("=" * 60 + "\n")

        # Open browser automatically
        webbrowser.open("http://localhost:3000")

        # Wait until user hits Ctrl+C
        while True:
            for p in processes:
                if p.poll() is not None:
                    print(f"\n[!] A process exited with code {p.returncode}")
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n\n[*] Shutting down...")
    finally:
        for p in processes:
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                p.kill()
        print("[*] All servers stopped. Goodbye!")


if __name__ == "__main__":
    main()
