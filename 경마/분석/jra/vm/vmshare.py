# Mac<->VM file exchange on the UTM host-only bridge. GET serves serve/, PUT writes upload/.
import http.server, os, sys
SERVE, UPLOAD = sys.argv[1], sys.argv[2]
class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=SERVE, **k)
    def do_PUT(self):
        name = os.path.basename(self.path)
        n = int(self.headers["Content-Length"])
        with open(os.path.join(UPLOAD, name), "wb") as f:
            while n:
                b = self.rfile.read(min(n, 1 << 20)); f.write(b); n -= len(b)
        self.send_response(201); self.end_headers()
http.server.ThreadingHTTPServer(("192.168.64.1", 8765), H).serve_forever()
