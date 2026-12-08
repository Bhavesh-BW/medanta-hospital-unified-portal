"""Medanta Hospital — Unified AI Operations Portal Gateway.

Serves the unified multi-module hospital dashboard and provides a single entrypoint
for all hospital AI operations (ICU PPE, Hand Hygiene, Cash Counter, Face Recognition).
"""

import os
import pathlib
import sys
import urllib.request
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent
DIST_DIR = ROOT / 'dist'

MIME_TYPES = {
    '.html': 'text/html; charset=utf-8',
    '.js': 'application/javascript; charset=utf-8',
    '.css': 'text/css; charset=utf-8',
    '.json': 'application/json',
    '.png': 'image/png',
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.svg': 'image/svg+xml',
    '.ico': 'image/x-icon',
    '.woff': 'font/woff',
    '.woff2': 'font/woff2',
}


class UnifiedPortalHandler(SimpleHTTPRequestHandler):
    def address_string(self):
        return self.client_address[0]

    def log_message(self, format, *args):
        # Clean logging
        pass

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS, PUT, DELETE, PATCH')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.end_headers()

    def handle_proxy(self, method='GET'):
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        target_url = qs.get('url', [None])[0]
        if not target_url:
            self.send_response(400)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(b'{"error": "Missing ?url= parameter"}')
            return

        # If deployed on the cloud server, optimize requests to loopback
        if os.environ.get('PORTAL_ON_SERVER') == '1' and '124.123.89.162' in target_url:
            target_url = target_url.replace('124.123.89.162', '127.0.0.1')

        body = None
        if method in ('POST', 'PUT', 'PATCH'):
            content_len = int(self.headers.get('Content-Length', 0))
            if content_len > 0:
                body = self.rfile.read(content_len)

        try:
            req = urllib.request.Request(target_url, data=body, method=method)
            req.add_header('User-Agent', 'MedantaPortalGateway/1.0')
            if self.headers.get('Content-Type'):
                req.add_header('Content-Type', self.headers.get('Content-Type'))

            with urllib.request.urlopen(req, timeout=8) as resp:
                data = resp.read()
                ct = resp.headers.get('Content-Type', 'application/json')
                self.send_response(resp.status)
                self.send_header('Content-Type', ct)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as e:
            try:
                data = e.read()
                ct = e.headers.get('Content-Type', 'application/json')
                self.send_response(e.code)
                self.send_header('Content-Type', ct)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(data)
            except Exception:
                pass
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            pass
        except Exception as e:
            try:
                self.send_response(502)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(f'{{"error": "Gateway proxy error: {str(e)}"}}'.encode('utf-8'))
            except Exception:
                pass

    def do_POST(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy('POST')
            return
        self.send_response(404)
        self.end_headers()

    def do_PUT(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy('PUT')
            return
        self.send_response(404)
        self.end_headers()

    def do_DELETE(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy('DELETE')
            return
        self.send_response(404)
        self.end_headers()

    def do_PATCH(self):
        if self.path.startswith('/proxy'):
            self.handle_proxy('PATCH')
            return
        self.send_response(404)
        self.end_headers()

    def do_GET(self):
        # Health check
        if self.path in ('/health', '/api/health'):
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(b'{"status": "ok", "app": "Medanta Hospital Unified AI Operations Portal"}')
            return

        # Reverse Proxy for CORS bypass
        if self.path.startswith('/proxy'):
            self.handle_proxy('GET')
            return

        # Serve static assets
        if DIST_DIR.exists():
            rel_path = self.path.split('?')[0].lstrip('/')
            target = (DIST_DIR / rel_path).resolve()

            # SPA Fallback: if not found or dir, serve index.html
            if not target.is_relative_to(DIST_DIR.resolve()) or not target.exists() or target.is_dir():
                target = DIST_DIR / 'index.html'

            if target.is_file():
                ext = target.suffix.lower()
                mime = MIME_TYPES.get(ext, 'application/octet-stream')
                content = target.read_bytes()

                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(content)))
                self.send_header('Access-Control-Allow-Origin', '*')

                if ext in ('.js', '.css', '.woff2'):
                    self.send_header('Cache-Control', 'public, max-age=86400')
                else:
                    self.send_header('Cache-Control', 'no-cache')

                self.end_headers()
                self.wfile.write(content)
                return

        self.send_response(404)
        self.end_headers()
        self.wfile.write(b'Not found')


def main():
    host = os.environ.get('PORTAL_HOST', '0.0.0.0')
    port = int(os.environ.get('PORTAL_PORT', '8200'))

    print("=" * 68)
    print("  🏥 MEDANTA HOSPITAL — UNIFIED AI OPERATIONS PORTAL")
    print("=" * 68)
    print(f"  Portal UI URL:         http://127.0.0.1:{port}")
    print("  Integrated Vision AI Engines (6 Modules):")
    print("    1. 🛡️  ICU PPE Compliance Monitor       (Local: 8186  | Server: 31018)")
    print("    2. 🧼  Hand Hygiene & OT Scrub Station   (Local: 8196  | Server: 31020)")
    print("    3. 💳  Cash & Service Counter Monitor     (Local: 8195  | Server: 31019)")
    print("    4. 🚗  Vehicle & Gate Journey Tracker    (Local: 8190  | Server: 31016)")
    print("    5. 👤  Biometric Face & Threat Hub       (Local: 8198  | Server: 31017)")
    print("    6. 👥  Employee Attendance & Movement     (Local: 8198  | Server: 31022)")
    print("=" * 68)

    server = ThreadingHTTPServer((host, port), UnifiedPortalHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nPortal server shut down gracefully.")
        server.server_close()


if __name__ == '__main__':
    main()

