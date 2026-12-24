import sys
import os
import time
import socket
import webbrowser
import threading

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.app import app

def find_available_port(start_port=5000, max_attempts=20):
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    return start_port

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    # If default 5000 is occupied, find next available port
    if os.environ.get('PORT') is None:
        port = find_available_port(5000)

    url = f'http://127.0.0.1:{port}'
    print("=" * 60)
    print("🌿 PlantGuard AI - Plant Disease Detection System")
    print(f"🚀 Server running at: {url}")
    print("=" * 60)

    def open_browser():
        time.sleep(1.2)
        try:
            webbrowser.open_new_tab(url)
        except Exception:
            pass

    # Only open browser on initial start, not on auto-reload cycles
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        threading.Thread(target=open_browser, daemon=True).start()

    app.run(debug=True, use_reloader=True, host='127.0.0.1', port=port)

