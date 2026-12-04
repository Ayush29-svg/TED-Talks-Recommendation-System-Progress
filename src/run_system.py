"""
Personalized TED Talks Recommendation System: Unified System Launcher
Launches the FastAPI backend REST API server and Streamlit frontend application.
Author: Ayush Gupta

Usage:
    python src/run_system.py          # Launches both Backend API and Streamlit UI
    python src/run_system.py --api     # Launches only the FastAPI Backend server
    python src/run_system.py --ui      # Launches only the Streamlit Frontend UI
"""
import os
import sys
import time
import argparse
import subprocess
import webbrowser

try:
    import urllib.request as url_request
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API_PORT = 8000
UI_PORT = 8501

def is_api_healthy(url="http://127.0.0.1:8000/health", timeout=2):
    """Check if the FastAPI backend service is responding with healthy status."""
    try:
        req = url_request.Request(url, headers={'User-Agent': 'SystemLauncher/1.0'})
        with url_request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False

def start_backend():
    """Start the FastAPI backend server with Uvicorn bound to both 127.0.0.1 and ::1."""
    print("=" * 65)
    print("🚀 Starting FastAPI Backend + Gradio AI Studio...")
    print(f"📍 API will be available at: http://localhost:{API_PORT}")
    print(f"📖 Swagger Documentation:   http://localhost:{API_PORT}/docs")
    print(f"🤖 Gradio AI Studio:        http://localhost:{API_PORT}/gradio")
    print("=" * 65)
    env = os.environ.copy()
    env["API_PORT"] = str(API_PORT)
    cmd = [sys.executable, os.path.join("src", "api.py")]
    return subprocess.Popen(cmd, cwd=BASE_DIR, env=env)

def start_frontend():
    """Start the Streamlit frontend dashboard."""
    print("=" * 65)
    print("🌐 Starting Streamlit Frontend Web Application...")
    print(f"📍 Frontend will be available at: http://localhost:{UI_PORT}")
    print("=" * 65)
    cmd = [
        sys.executable, "-m", "streamlit", "run", "src/app.py",
        "--server.port", str(UI_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ]
    return subprocess.Popen(cmd, cwd=BASE_DIR)

def main():
    parser = argparse.ArgumentParser(description="TED Talks Recommendation System Runner")
    parser.add_argument("--api", action="store_true", help="Run only the FastAPI backend server")
    parser.add_argument("--ui", action="store_true", help="Run only the Streamlit frontend application")
    args = parser.parse_args()

    processes = []

    try:
        if args.api:
            p_api = start_backend()
            processes.append(p_api)
            p_api.wait()
        elif args.ui:
            p_ui = start_frontend()
            processes.append(p_ui)
            p_ui.wait()
        else:
            # Full integrated launch: Start API first, wait for health, then start Frontend
            p_api = start_backend()
            processes.append(p_api)

            print("\n⏳ Waiting for Backend API models and dataset to initialize...")
            max_wait = 25
            started = False
            for _ in range(max_wait):
                time.sleep(1)
                if is_api_healthy():
                    started = True
                    break

            if started:
                print("✅ Backend API is ONLINE and ready!\n")
            else:
                print("⚠️ Backend API initialization took longer than expected. Launching frontend anyway...\n")

            p_ui = start_frontend()
            processes.append(p_ui)

            # Keep parent process alive while children run
            while True:
                time.sleep(1)

    except KeyboardInterrupt:
        print("\n\n🛑 Received shutdown signal. Gracefully stopping all services...")
        for p in processes:
            p.terminate()
            try:
                p.wait(timeout=3)
            except Exception:
                p.kill()
        print("✅ All services stopped cleanly.")

if __name__ == "__main__":
    main()
