"""답변 언어 검사 — 한국어 답에 한자·가나가 섞이면 한 번만 다시 묻는다(가짜 모델)."""
import argparse

import pytest

HITS = [({"date": "2025-01-15", "source": "claude", "topic": "caching", "file": "a.jsonl",
          "text": "user: 캐시 TTL"}, 0.72)]
CLEAN = "TTL 은 24시간(86400초)으로 잡았어요 — `Redis` 기준・확정 ✅"


@pytest.fixture
def model(monkeypatch):
    """정해 둔 답을 차례로 내는 가짜 모델. 받은 프롬프트를 기록한다."""
    import rag
    state = {"answers": [], "prompts": []}

    def generate(prompt):
        state["prompts"].append(prompt)
        return state["answers"].pop(0)

    monkeypatch.setattr(rag, "generate", generate)
    monkeypatch.setattr(rag, "ANSWER_GUARD", True)
    return state


def test_clean_answer_is_asked_once(model):
    import rag
    model["answers"] = [CLEAN]
    assert rag.answer("캐시 TTL 왜 24시간?", HITS) == CLEAN
    assert model["prompts"] == [rag.build_prompt("캐시 TTL 왜 24시간?", HITS)]


@pytest.mark.parametrize("bad", [
    "24시간으로 잡았어요. 因为需要", "안드로イ드 심사", "ひらがな", "ｱ 반각", "𠮷 확장 한자",
])
def test_mixed_answer_is_asked_again_with_a_stricter_prompt(model, bad):
    import rag
    model["answers"] = [bad, CLEAN]
    assert rag.answer("캐시 TTL 왜 24시간?", HITS) == CLEAN
    first, second = model["prompts"]
    assert second.startswith(first) and len(second) > len(first)


def test_second_failure_is_shown_with_a_warning_and_not_retried_again(model):
    import rag
    model["answers"] = ["첫 답 因为", "둘째 답 因为"]
    out = rag.answer("캐시 TTL 왜 24시간?", HITS)
    assert out == "둘째 답 因为\n\n" + rag.GUARD_WARNING
    assert "\n" not in rag.GUARD_WARNING and len(model["prompts"]) == 2


@pytest.mark.parametrize("question", ["why 24h?", "和合本 원본은 어디서 받았지?"])
def test_guard_only_looks_at_plain_korean_questions(model, question):
    import rag
    model["answers"] = ["和合本 입니다"]
    assert rag.answer(question, HITS) == "和合本 입니다"


def test_guard_can_be_switched_off(model, monkeypatch):
    import rag
    monkeypatch.setattr(rag, "ANSWER_GUARD", False)
    model["answers"] = ["첫 답 因为"]
    assert rag.answer("캐시 TTL 왜 24시간?", HITS) == "첫 답 因为"


def test_ask_command_uses_the_guard(model, monkeypatch, capsys):
    import rag
    monkeypatch.setattr(rag, "load_index", lambda: ([0], [HITS[0][0]]))
    monkeypatch.setattr(rag, "search", lambda *a, **k: (HITS, 0.72))
    model["answers"] = ["첫 답 因为", CLEAN]
    rag.cmd_ask(argparse.Namespace(question="캐시 왜?", k=6, min_sim=0.45, alpha=1.0,
                                   topic=None, since=None, until=None))
    out = capsys.readouterr().out
    assert CLEAN in out and "因为" not in out and "2025-01-15 a.jsonl" in out
