"""다른 언어의 화면이나 인터넷에서 부를 때 켜는 작은 서버.
내 컴퓨터에서: python server.py  →  http://127.0.0.1:8765/recommend 에 JSON을 POST (궁합용 세 코스는 /choices)
인터넷에 올릴 때(환경 변수): HOST=0.0.0.0, PORT=올리는 곳이 정해 준 번호, ALLOW_ORIGIN=화면 주소(예: https://our-app.example)"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from date_api import 세코스, 추천하기

ORIGIN = os.environ.get("ALLOW_ORIGIN", "*"); MAX = 20_000; ONE = Lock()  # 추천기는 한 번에 하나씩 계산

class H(BaseHTTPRequestHandler):
    timeout = 15  # 보내다 만 요청이 자리를 차지하지 않게 함

    def send(self, code, body=None):
        b = json.dumps(body, ensure_ascii=False, allow_nan=False).encode() if body is not None else b""
        self.send_response(code)
        for k, v in (("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(b))), ("Access-Control-Allow-Origin", ORIGIN),
                     ("Access-Control-Allow-Headers", "Content-Type"), ("Access-Control-Allow-Methods", "POST, OPTIONS")): self.send_header(k, v)
        try: self.end_headers(); self.wfile.write(b)
        except ConnectionError: self.close_connection = True  # 부른 쪽이 먼저 끊음

    def do_OPTIONS(self): self.send(204)

    def do_GET(self):  # 켜져 있는지 확인하는 주소
        self.send(200, {"상태": "켜짐"}) if self.path in ("/", "/health") else self.send(404, {"오류": "추천은 /recommend, 세 코스 고르기는 /choices 에 POST로 보내 주세요"})

    def do_POST(self):
        부름 = {"/recommend": 추천하기, "/choices": 세코스}.get(self.path)
        if not 부름: return self.send(404, {"오류": "주소는 /recommend 또는 /choices 입니다"})
        try: size = int(self.headers.get("Content-Length", 0))
        except ValueError: size = -1
        if not 0 <= size <= MAX: self.close_connection = True; return self.send(413, {"오류": "요청이 너무 큽니다"})
        try: q = json.loads(self.rfile.read(size))
        except ValueError: return self.send(400, {"오류": "JSON 모양이 아닙니다"})
        try:
            with ONE: out = 부름(q)
        except (ValueError, TypeError) as e: return self.send(400, {"오류": str(e)})
        except Exception as e: print("오류:", repr(e), file=sys.stderr, flush=True); return self.send(500, {"오류": "추천을 만들지 못했습니다"})
        self.send(200, out)

    def log_message(self, *a): pass

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1"); port = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("PORT", 8765))
    print(f"http://{host}:{port}/recommend  (끄기: Ctrl+C)", flush=True); ThreadingHTTPServer((host, port), H).serve_forever()
