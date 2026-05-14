import webbrowser
from http.server import HTTPServer, SimpleHTTPRequestHandler


class CORSHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()


url = "https://ome.github.io/ome-ngff-validator/?source=http://localhost:8000/BBBC032_v1.ome.zarr"
webbrowser.open(url)

HTTPServer(("0.0.0.0", 8000), CORSHandler).serve_forever()
