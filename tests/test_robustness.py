"""ingest 가 일시 오류와 중단을 견디는지 — 재시도, 중간 저장, localhost 주소 고정."""
import io
import json
import os
import urllib.error
from email.message import Message

import numpy as np
import pytest
from conftest import write_log


def _http_error(code):
    return urllib.error.HTTPError("http://x", code, "오류", Message(), io.BytesIO(b""))


@pytest.fixture
def fake_ollama(monkeypatch):
    """urlopen 이 plan 에 적힌 오류를 차례로 내고, 다 쓰면 정상 응답한다. 대기는 기록만 한다."""
    import rag
    state = {"plan": [], "calls": 0, "waits": []}

    def urlopen(_req, timeout=None):
        state["calls"] += 1
        if state["plan"]:
            raise state["plan"].pop(0)
        return io.BytesIO(json.dumps({"response": "정상"}).encode("utf-8"))

    monkeypatch.setattr(rag, "OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr(rag.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(rag.time, "sleep", state["waits"].append)
    rag._base_url.cache_clear()
    yield state
    rag._base_url.cache_clear()


def test_post_retries_transient_errors(fake_ollama):
    import rag
    fake_ollama["plan"] = [_http_error(500), urllib.error.URLError(OSError(14, "Bad address")),
                           ConnectionResetError("끊김")]
    assert rag._post("/api/generate", {}) == {"response": "정상"}
    assert fake_ollama["calls"] == 4
    assert fake_ollama["waits"] == [0.2, 0.4, 0.8]      # 점점 길게


def test_post_gives_up_after_the_limit(fake_ollama):
    import rag
    fake_ollama["plan"] = [_http_error(500) for _ in range(100)]
    with pytest.raises(rag.OllamaError):
        rag._post("/api/generate", {})
    assert fake_ollama["calls"] == rag.RETRIES + 1
    assert max(fake_ollama["waits"]) <= 5


@pytest.mark.parametrize("error", [
    _http_error(404),                                               # 모델 없음 등
    urllib.error.URLError(ConnectionRefusedError("서버 꺼짐")),
    TimeoutError("시간 초과"),
], ids=["404", "refused", "timeout"])
def test_post_reports_permanent_errors_at_once(fake_ollama, error):
    import rag
    fake_ollama["plan"] = [error]
    with pytest.raises(rag.OllamaError):
        rag._post("/api/generate", {})
    assert fake_ollama["calls"] == 1 and fake_ollama["waits"] == []


def test_base_url_pins_localhost_once(monkeypatch):
    import rag
    tried = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def getpeername(self):
            return ("::1", 11434, 0, 0)

    def connect(addr, timeout=None):
        tried.append(addr)
        return Conn()

    monkeypatch.setattr(rag.socket, "create_connection", connect)
    monkeypatch.setattr(rag, "OLLAMA_URL", "http://localhost:11434")
    rag._base_url.cache_clear()
    assert [rag._base_url() for _ in range(3)] == ["http://[::1]:11434"] * 3
    assert tried == [("localhost", 11434)]
    # 직접 지정한 주소는 손대지 않는다
    monkeypatch.setattr(rag, "OLLAMA_URL", "http://ollama:11434")
    rag._base_url.cache_clear()
    assert rag._base_url() == "http://ollama:11434" and len(tried) == 1
    rag._base_url.cache_clear()


def test_interrupted_ingest_continues_from_checkpoint(rag_env, monkeypatch):
    rag = rag_env
    monkeypatch.setattr(rag, "CHECKPOINT_EVERY", 2)
    write_log(rag, "a.jsonl", [{"date": "2025-01-01", "role": "user", "text": "처음 기록"}])
    rag.cmd_ingest(None)
    before = rag.load_index()[1]
    for i in range(5):
        write_log(rag, f"b{i}.jsonl",
                  [{"date": "2025-01-02", "role": "user", "text": f"새 기록 {i}번"}])

    real, calls = rag.embed, []

    def dies_on_fourth(text):
        if len(calls) == 3:
            raise rag.OllamaError("끊김")
        calls.append(text)
        return real(text)

    monkeypatch.setattr(rag, "embed", dies_on_fourth)
    with pytest.raises(rag.OllamaError):
        rag.cmd_ingest(None)
    assert rag.load_index()[1] == before                # 끊겨도 기존 인덱스는 그대로
    assert os.path.exists(rag._partial_path())

    calls.clear()
    monkeypatch.setattr(rag, "embed", lambda t: (calls.append(t), real(t))[1])
    rag.cmd_ingest(None)
    assert len(calls) == 3                              # 5개 중 저장된 2개는 다시 하지 않는다
    assert not os.path.exists(rag._partial_path())
    mat, metas = rag.load_index()
    assert len(metas) == 6
    assert np.allclose(mat, np.vstack([real(m["text"]) for m in metas]))
