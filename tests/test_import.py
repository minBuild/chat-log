"""import_logs.py 단위 테스트 — 변환 정확도와 멱등성."""
import datetime
import json
import os


def test_slugify_keeps_korean_drops_symbols():
    import import_logs as il
    assert il.slugify("결제 / API: 검토!") == "결제-API-검토"
    assert il.slugify("") == "untitled"


def test_assistant_text_extracts_only_text_blocks():
    import import_logs as il
    content = [
        {"type": "thinking", "thinking": "속으로 생각"},
        {"type": "text", "text": "보이는 답"},
        {"type": "tool_use", "name": "Bash"},
    ]
    assert il._cc_assistant_text(content) == "보이는 답"
    assert il._cc_assistant_text("문자열 그대로") == "문자열 그대로"


def _write_session(path):
    """Claude Code 세션 transcript 한 개를 흉내낸다."""
    lines = [
        {"type": "mode", "mode": "normal"},
        {"type": "ai-title", "aiTitle": "결제 흐름 분석"},
        {"type": "user", "timestamp": "2025-05-01T09:00:00Z", "cwd": "/Users/x/payflow",
         "message": {"role": "user", "content": "결제 흐름 알려줘"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "생각중"},
            {"type": "text", "text": "이렇게 흐릅니다"}]}},
        # tool_result(user-list) 는 노이즈 → 버려져야 함
        {"type": "user", "message": {"role": "user",
         "content": [{"type": "tool_result", "content": "ls 결과..."}]}},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for o in lines:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def test_parse_session_extracts_dialog_and_topic(tmp_path):
    import import_logs as il
    sess = tmp_path / "abcd1234.jsonl"
    _write_session(str(sess))
    title, topic, recs = il._cc_parse_session(str(sess))
    assert title == "결제 흐름 분석"
    assert topic == "payflow"                       # cwd 의 마지막 경로 조각
    assert [(r["role"], r["text"]) for r in recs] == [
        ("user", "결제 흐름 알려줘"),
        ("assistant", "이렇게 흐릅니다"),
    ]                                               # tool_result 는 제외됨


def _write_lines(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for o in lines:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")


def test_parse_session_drops_compact_summaries_by_default(tmp_path):
    import import_logs as il
    sess = tmp_path / "abcd1234.jsonl"
    _write_lines(sess, [
        {"type": "user", "timestamp": "2025-05-01T09:00:00Z", "cwd": "/Users/x/payflow",
         "isCompactSummary": True, "message": {"role": "user", "content": "이전 대화 요약: ..."}},
        {"type": "user", "timestamp": "2025-05-01T09:01:00Z",
         "message": {"role": "user", "content": "이전 대화 요약: 이라고 내가 직접 쓴 글"}},
    ])
    _, topic, recs = il._cc_parse_session(str(sess))
    # 본문이 아니라 표식으로 가른다 — 비슷한 글을 직접 쓴 메시지는 남는다
    assert [r["text"] for r in recs] == ["이전 대화 요약: 이라고 내가 직접 쓴 글"]
    assert topic == "payflow"                       # 요약 줄에만 있는 cwd 도 주제에는 쓴다
    assert len(il._cc_parse_session(str(sess), keep_summaries=True)[2]) == 2


def _queued(prompt, kind, ts="2025-05-02T03:00:00Z"):
    return {"type": "attachment", "timestamp": ts, "cwd": "/Users/x/payflow",
            "attachment": {"type": "queued_command", "prompt": prompt, "origin": {"kind": kind}}}


def test_parse_session_keeps_messages_typed_while_working(tmp_path):
    import import_logs as il
    sess = tmp_path / "abcd1234.jsonl"
    _write_session(str(sess))
    with open(sess, "a", encoding="utf-8") as f:
        for o in [_queued("환불도 같이 봐줘", "human"),
                  _queued([{"type": "text", "text": "목록으로 온 글"}], "human"),
                  _queued("<task-notification>...", "task-notification"),
                  _queued("다른 에이전트의 보고", "peer"),
                  {"type": "attachment", "attachment": {"type": "todo_reminder"}}]:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    _, _, recs = il._cc_parse_session(str(sess))
    assert [(r["role"], r["text"]) for r in recs[2:]] == [
        ("user", "환불도 같이 봐줘"), ("user", "목록으로 온 글")]
    assert recs[2]["date"] == "2025-05-02"          # 세션 첫날이 아니라 입력한 날


def test_local_date_near_midnight():
    """자정 앞뒤의 현지 시각을 UTC 로 바꿔 넣어도 현지 날짜가 나와야 한다(어느 시간대에서든)."""
    import import_logs as il
    for hour, minute in [(0, 30), (23, 30)]:
        local = datetime.datetime(2025, 5, 2, hour, minute)
        utc = local.astimezone(datetime.timezone.utc)
        assert il._cc_local_date(utc.strftime("%Y-%m-%dT%H:%M:%S.000Z")) == "2025-05-02"
    assert il._cc_local_date(None) == ""
    assert il._cc_local_date("2025-05-02") == "2025-05-02"
    assert il._cc_local_date("날짜 아님") == "날짜 아님"


def test_claude_code_import_is_idempotent(tmp_path, monkeypatch):
    import import_logs as il
    src = tmp_path / "src"
    src.mkdir()
    _write_session(str(src / "session-uuid-1.jsonl"))
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(il, "LOG_DIR", str(logs))

    il.import_claude_code(str(src), None)
    first = sorted(os.listdir(logs))
    il.import_claude_code(str(src), None)           # 한 번 더
    second = sorted(os.listdir(logs))
    assert first == second and len(first) == 1, "재실행해도 파일이 늘면 안 된다(멱등)"


def test_claude_code_prune_removes_stale_sessions(tmp_path, monkeypatch):
    import import_logs as il
    src = tmp_path / "src"
    src.mkdir()
    # 세션 파일명이 uuid 형태여야 prune 패턴에 매칭된다
    _write_session(str(src / "aaaaaaaa-1111-2222-3333-444444444444.jsonl"))
    _write_session(str(src / "bbbbbbbb-5555-6666-7777-888888888888.jsonl"))
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(il, "LOG_DIR", str(logs))

    il.import_claude_code(str(src), None)
    assert len(list(logs.glob("*.jsonl"))) == 2

    (src / "bbbbbbbb-5555-6666-7777-888888888888.jsonl").unlink()   # 원본 세션 삭제
    il.import_claude_code(str(src), None, prune=True)
    remaining = list(logs.glob("*.jsonl"))
    assert len(remaining) == 1 and "aaaaaaaa" in remaining[0].name


def test_claude_export_import(tmp_path, monkeypatch):
    import import_logs as il
    conv = tmp_path / "conversations.json"
    conv.write_text(json.dumps([{
        "uuid": "c1", "name": "캐시 정책", "created_at": "2025-01-15T00:00:00Z",
        "chat_messages": [
            {"sender": "human", "created_at": "2025-01-15T00:00:00Z", "text": "왜 24시간?"},
            {"sender": "assistant", "created_at": "2025-01-15T00:01:00Z", "text": "하루 갱신이라"},
        ],
    }], ensure_ascii=False), encoding="utf-8")
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(il, "LOG_DIR", str(logs))

    il.import_claude_export(str(conv), topic_override="caching")
    out = list(logs.glob("*.jsonl"))
    assert len(out) == 1
    recs = [json.loads(line) for line in out[0].read_text(encoding="utf-8").splitlines()]
    assert [r["role"] for r in recs] == ["user", "assistant"]
    assert all(r["topic"] == "caching" for r in recs)
    assert recs[0]["date"] == "2025-01-15"


def test_claude_code_import_masks_personal_data(tmp_path, monkeypatch, capsys):
    import import_logs as il
    src = tmp_path / "src"
    src.mkdir()
    _write_lines(src / "s1.jsonl", [
        {"type": "user", "timestamp": "2025-05-01T09:00:00Z", "cwd": "/Users/x/payflow",
         "message": {"role": "user", "content": "010-1234-5678 로 연락 줘"}},     # 제목이 없는 세션
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text", "text": "메일은 hong@shop.test 입니다"}]}},
    ])
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(il, "LOG_DIR", str(logs))
    il._PERSONAL.clear()
    il.import_claude_code(str(src), None)
    out = next(logs.iterdir())
    text = out.read_text(encoding="utf-8")
    assert "[전화번호] 로 연락 줘" in text and "[이메일]" in text
    assert "1234" not in text and "1234" not in out.name     # 첫 문장으로 만든 파일명도 가린다
    assert il._PERSONAL == {"전화번호": 1, "이메일": 1}

    il.import_claude_code(str(src), None, do_personal=False)
    assert any("010-1234-5678" in p.read_text(encoding="utf-8") for p in logs.iterdir())


def test_claude_code_import_redacts_secrets_by_default(tmp_path, monkeypatch):
    import import_logs as il
    src = tmp_path / "src"
    src.mkdir()
    lines = [
        {"type": "user", "timestamp": "2025-05-01T09:00:00Z", "cwd": "/Users/x/payflow",
         "message": {"role": "user", "content": "토큰 알려줘"}},
        {"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "text",
             "text": "GITHUB_TOKEN=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 입니다"}]}},
    ]
    with open(src / "s1.jsonl", "w", encoding="utf-8") as f:
        for o in lines:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(il, "LOG_DIR", str(logs))
    il.import_claude_code(str(src), None)
    text = open(next(logs.iterdir()), encoding="utf-8").read()
    assert "ghp_" not in text and "GITHUB_TOKEN=[REDACTED:github]" in text
    assert il._MASKED["n"] >= 1
