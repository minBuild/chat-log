"""끝나지 않는 답 — 길이 상한과 시간 초과 처리(가짜 모델)."""
import argparse
import io
import json
import urllib.error

import pytest

HITS = [({"date": "2025-01-15", "source": "claude", "topic": "caching", "file": "a.jsonl",
          "text": "user: 캐시 TTL"}, 0.72)]


@pytest.fixture
def model(monkeypatch):
    """num_predict 를 지키는 가짜 모델. words 가 None 이면 끝없이 같은 말을 한다."""
    import rag
    state = {"words": ["24시간", "입니다"], "error": None, "sent": []}

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        state["sent"].append((body, timeout))
        if state["error"]:
            raise state["error"]
        limit = body["options"]["num_predict"]
        words = state["words"] or ["또"] * (limit + 1)
        end = {"done": True, "done_reason": "length" if len(words) > limit else "stop"}
        if body["stream"]:
            lines = [{"response": w, "done": False} for w in words[:limit]] + [end]
            return io.BytesIO("\n".join(json.dumps(x) for x in lines).encode())
        return io.BytesIO(json.dumps({"response": " ".join(words[:limit]), **end}).encode())

    monkeypatch.setattr(rag, "OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr(rag.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(rag, "MAX_TOKENS", 20)
    monkeypatch.setattr(rag, "TIMEOUT", 7)
    rag._base_url.cache_clear()
    yield state
    rag._base_url.cache_clear()


def test_normal_answer_is_unchanged(model):
    import rag
    assert rag.generate("질문") == "24시간 입니다"
    assert "".join(rag.generate_stream("질문")) == "24시간입니다"
    assert [(b["options"], t) for b, t in model["sent"]] == [({"num_predict": 20}, 7)] * 2


@pytest.mark.parametrize("call", [
    lambda rag: rag.generate("질문"),
    lambda rag: "".join(rag.generate_stream("질문")),
], ids=["ask", "stream"])
def test_endless_answer_is_cut_with_a_one_line_notice(model, call):
    import rag
    model["words"] = None
    body, _, notice = call(rag).partition("\n\n")
    assert body.count("또") == 20
    assert notice.startswith("[주의]") and "20토큰" in notice and "\n" not in notice


def test_cut_notice_does_not_trigger_the_language_guard(model):
    import rag
    model["words"] = None
    rag.answer("캐시 왜?", HITS)
    assert len(model["sent"]) == 1


@pytest.mark.parametrize("error", [TimeoutError("timed out"),
                                   urllib.error.URLError(TimeoutError("timed out"))])
def test_timeout_shows_the_records_and_ends_with_an_error(model, monkeypatch, capsys, error):
    import rag
    model["error"] = error
    monkeypatch.setattr(rag, "load_index", lambda: ([0], [HITS[0][0]]))
    monkeypatch.setattr(rag, "search", lambda *a, **k: (HITS, 0.72))
    with pytest.raises(rag.OllamaTimeout, match="7초"):
        rag.cmd_ask(argparse.Namespace(question="캐시 왜?", k=6, min_sim=0.45, alpha=1.0,
                                       topic=None, since=None, until=None))
    assert "2025-01-15 a.jsonl" in capsys.readouterr().out
    assert len(model["sent"]) == 1                          # 시간 초과는 다시 시도하지 않는다


def test_connection_failure_is_not_reported_as_a_timeout(model):
    import rag
    model["error"] = urllib.error.URLError(ConnectionRefusedError("서버 꺼짐"))
    with pytest.raises(rag.OllamaError) as e:
        rag.generate("질문")
    assert not isinstance(e.value, rag.OllamaTimeout) and "ollama serve" in str(e.value)
