# /// script
# requires-python = ">=3.10"
# ///
"""视频第 6、7 段录制服务：托管舞台站点，并接收页面逐帧 POST 回来的 PNG。

用法：uv run scripts/video_record.py --site live2d_out/gemini/site --frames live2d_out/gemini/video/stage_frames
页面里对每帧 canvas.toBlob 后 POST 到 /__frame/<段名>/<序号>.png 即存盘；
网格线框、骨骼等一次性数据 POST 到 /__data/<名>.json|png。只监听本机。
"""
import argparse
import functools
import http.server
import re
from pathlib import Path

NAME = re.compile(r"^/__frame/([A-Za-z0-9_-]+)/(\d{1,5})\.png$")
DATA = re.compile(r"^/__data/([A-Za-z0-9_-]+\.(?:json|png))$")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    frames = Path(a.frames).resolve()
    frames.mkdir(parents=True, exist_ok=True)

    class H(http.server.SimpleHTTPRequestHandler):
        extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                          ".wasm": "application/wasm", ".js": "text/javascript", ".k2d": "application/octet-stream"}

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def log_message(self, *x):
            pass

        def do_POST(self):
            m, dm = NAME.match(self.path), DATA.match(self.path)
            n = int(self.headers.get("Content-Length", 0))
            if not (m or dm) or n <= 0 or n > 50_000_000:
                self.send_error(400)
                return
            if dm:
                (frames / dm.group(1)).write_bytes(self.rfile.read(n))
            else:
                d = frames / m.group(1)
                d.mkdir(exist_ok=True)
                (d / f"{int(m.group(2)):05d}.png").write_bytes(self.rfile.read(n))
            self.send_response(204)
            self.end_headers()

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(H, directory=str(Path(a.site).resolve())))
    print(f"录制服务：http://127.0.0.1:{a.port}/  帧目录 {frames}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
