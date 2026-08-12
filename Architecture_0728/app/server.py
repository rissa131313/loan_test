from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .config import settings
from .data_loader import load_knowledge_base
from .flow_engine import FlowEngine, FlowError, MissingProductFlow
from .schemas import ChatSession
from .session_store import list_session_summaries, load_sessions, save_session


kb = load_knowledge_base()
engine = FlowEngine(kb)
sessions: dict[str, ChatSession] = load_sessions()


class JsonHandler(BaseHTTPRequestHandler):
    server_version = "R2PoCBackend/0.1"

    def do_HEAD(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            return self._send_static_head("index.html")
        if path.startswith("/static/"):
            return self._send_static_head(path.removeprefix("/static/"))
        if path in {"/health", "/products", "/models", "/sessions"}:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            return
        return self._send_error(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            return self._send_static_file("index.html")
        if path.startswith("/static/"):
            return self._send_static_file(path.removeprefix("/static/"))
        if path == "/health":
            return self._send_json(
                {
                    "status": "ok",
                    "products": kb.available_product_codes(),
                    "models": engine.nlu.available_models(),
                }
            )
        if path == "/models":
            return self._send_json({"models": engine.nlu.available_models()})
        if path == "/products":
            return self._send_json(self._products_payload())
        if path == "/sessions":
            model_provider = self._query_params().get("modelProvider")
            summaries = list_session_summaries(sessions)
            if model_provider:
                normalized = engine.nlu._normalize_provider(model_provider)
                summaries = [item for item in summaries if item["modelProvider"] == normalized]
            return self._send_json({"sessions": summaries})
        if path.startswith("/sessions/"):
            session_id = path.removeprefix("/sessions/").strip("/")
            session = sessions.get(session_id)
            if not session:
                return self._send_error(HTTPStatus.NOT_FOUND, "session_not_found", "Session not found")
            return self._send_json(engine.serialize_session(session))
        return self._send_error(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/sessions":
                return self._create_session(body)
            if path.startswith("/sessions/") and path.endswith("/messages"):
                session_id = path.removeprefix("/sessions/").removesuffix("/messages").strip("/")
                return self._send_message(session_id, body)
            return self._send_error(HTTPStatus.NOT_FOUND, "not_found", "Endpoint not found")
        except MissingProductFlow as exc:
            return self._send_error(
                HTTPStatus.CONFLICT,
                "missing_product_flow",
                f"{exc.product_code} 상담 플로우 파일이 없습니다.",
                {"productCode": exc.product_code, "file": exc.file_name},
            )
        except FlowError as exc:
            return self._send_error(HTTPStatus.BAD_REQUEST, "flow_error", str(exc))
        except json.JSONDecodeError:
            return self._send_error(HTTPStatus.BAD_REQUEST, "invalid_json", "Request body must be JSON")

    def _create_session(self, body: dict[str, Any]) -> None:
        # 메시지 없이 세션만 생성하는 경우(완전한 최초 진입) 특정 domain으로 단정하지 않고
        # LOAN_ROOT 선택 화면이 뜨도록 domain-중립 메시지를 기본값으로 사용한다.
        message = str(body.get("message") or "대출 상담을 시작하고 싶어요")
        model_provider = str(body.get("modelProvider") or "mock")
        session = ChatSession(model_provider=engine.nlu._normalize_provider(model_provider))
        sessions[session.session_id] = session
        response = engine.start(session, message, model_provider=model_provider)
        save_session(session)
        self._send_json({"session": engine.serialize_session(session), "response": response}, HTTPStatus.CREATED)

    def _send_message(self, session_id: str, body: dict[str, Any]) -> None:
        session = sessions.get(session_id)
        if not session:
            return self._send_error(HTTPStatus.NOT_FOUND, "session_not_found", "Session not found")
        message = str(body.get("message") or "").strip()
        if not message:
            return self._send_error(HTTPStatus.BAD_REQUEST, "empty_message", "message is required")
        response = engine.reply(session, message)
        save_session(session)
        self._send_json({"session": engine.serialize_session(session), "response": response})

    def _query_params(self) -> dict[str, str]:
        query = urlparse(self.path).query
        params: dict[str, str] = {}
        if not query:
            return params
        for pair in query.split("&"):
            if not pair:
                continue
            key, _, value = pair.partition("=")
            params[key] = value
        return params

    def _products_payload(self) -> dict[str, Any]:
        linked = {}
        integrated = kb.products.get("INTEGRATED", {})
        for code, info in integrated.get("_meta", {}).get("linkedFlows", {}).items():
            linked[code] = {
                **info,
                "available": kb.product_exists(code),
            }
        return {
            "available": kb.available_product_codes(),
            "files": kb.product_files,
            "models": engine.nlu.available_models(),
            "linkedFlows": linked,
            "qaSummary": kb.qa.get("summary"),
            "fewshotCount": len(kb.fewshot.get("fewshots", [])),
        }

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise json.JSONDecodeError("Object expected", raw.decode("utf-8"), 0)
        return data

    def _send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _send_static_file(self, relative_path: str) -> None:
        requested = (settings.static_dir / relative_path).resolve()
        static_file = self._resolve_static_file(relative_path)
        if isinstance(static_file, tuple):
            status, code, message = static_file
            return self._send_error(status, code, message)

        data = static_file.read_bytes()
        content_type = self._content_type(static_file)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_static_head(self, relative_path: str) -> None:
        static_file = self._resolve_static_file(relative_path)
        if isinstance(static_file, tuple):
            status, code, message = static_file
            return self._send_error(status, code, message)

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{self._content_type(static_file)}; charset=utf-8")
        self.send_header("Content-Length", str(static_file.stat().st_size))
        self.end_headers()

    def _resolve_static_file(self, relative_path: str):
        requested = (settings.static_dir / relative_path).resolve()
        static_root = settings.static_dir.resolve()
        if static_root not in requested.parents and requested != static_root:
            return (HTTPStatus.FORBIDDEN, "forbidden", "Invalid static path")
        if not requested.is_file():
            return (HTTPStatus.NOT_FOUND, "not_found", "Static file not found")
        return requested

    def _content_type(self, path) -> str:
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            content_type = "text/javascript"
        return content_type

    def _send_error(
        self,
        status: HTTPStatus,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        self._send_json({"error": {"code": code, "message": message, "details": details or {}}}, status)

    def log_message(self, format: str, *args: Any) -> None:
        return


def run() -> None:
    server = ThreadingHTTPServer((settings.host, settings.port), JsonHandler)
    print(f"R2 PoC backend listening on http://{settings.host}:{settings.port}")
    server.serve_forever()


if __name__ == "__main__":
    run()
