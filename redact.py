"""
redact : 대화 로그·메모에 섞여 들어온 비밀값(토큰·키·비밀번호·복구 코드)과 개인정보를 마스킹한다.

AI 대화에는 Notion/Confluence/코드에서 복사된 토큰이 그대로 실리기 쉽다. 로그를 로컬에만 두더라도
인덱스 → 검색 결과 → 다음 대화로 다시 번지므로, import 와 결론 메모 저장 시점에 한 번 지운다.

패턴은 정밀도 우선이다(오탐이 적은 것만). 모양이 뚜렷한 토큰은 통째로 가리고,
`api_key=값` 꼴은 키 이름을 남긴 채 값만 가린다. 마스킹된 자리는 `[REDACTED:종류]` 로 남아
"여기에 뭔가 있었다"는 사실은 검색된다.

개인정보(전화·주민등록·카드·계좌번호, 이메일)는 mask_personal() 이 `[전화번호]` 꼴로 바꾼다.
import 때만 쓴다. 사람 이름과 주소는 모양으로 가릴 수 없어서 남는다.
"""
from __future__ import annotations

import datetime
import os
import re
from collections import Counter
from collections.abc import Callable
from fnmatch import fnmatchcase

MASK = "[REDACTED:{kind}]"

# (종류, 정규식). 그룹이 2개면 1번 그룹은 남기고 2번 그룹만 가린다(예: "Bearer " 접두사 유지).
_TOKEN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private-key", re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("slack", re.compile(r"\bxox[abeprs]-[A-Za-z0-9-]{10,}\b")),
    ("aws", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("openai", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"(?i)(\bbearer\s+)([A-Za-z0-9._~+/=-]{20,})")),
]

# key: 값 / key=값 꼴 — 키 이름(1)과 구분자(2)는 남기고 값(3)만 가린다.
# 키 이름은 api_key·secret·token·password 로 끝나는 식별자(GITHUB_TOKEN, ELEVEN_API_KEY 등).
# 값이 8자 미만이면 비밀로 보지 않고, 이미 가려진 값([REDACTED:…])은 다시 세지 않는다.
_ASSIGN_RE = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*?(?:api[_-]?key|secret[_-]?key|client[_-]?secret|access[_-]?token|"
    r"refresh[_-]?token|auth[_-]?token|private[_-]?key|password|passwd|secret|token))\b"
    r"(\s*[:=]\s*[\"']?)(?!\[REDACTED)([^\s\"',;]{8,})"
)

# "recovery code" / "복구 코드" 가 적힌 줄에서는 코드 모양 토큰을 전부 가린다
# (abcde-12345 처럼 하이픈으로 이어진 것, 숫자가 섞인 8자 이상 영숫자).
_RECOVERY_LINE_RE = re.compile(r"(?i)recovery\s*codes?|복구\s*코드|백업\s*코드")
_CODE_RE = re.compile(r"\b[A-Za-z0-9]{4,}-[A-Za-z0-9]{4,}\b|\b(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{8,}\b")

Repl = Callable[[re.Match[str]], str]


def _token_repl(mask: str) -> Repl:
    def repl(m: re.Match[str]) -> str:
        return (m.group(1) if m.re.groups >= 2 else "") + mask
    return repl


def _assign_repl(m: re.Match[str]) -> str:
    return m.group(1) + m.group(2) + MASK.format(kind="secret")


def redact_text(text: str) -> tuple[str, int]:
    """비밀값을 마스킹한 텍스트와 마스킹 건수를 돌려준다. 비밀값이 없으면 원문 그대로, 0."""
    count = 0

    def sub(pattern: re.Pattern[str], repl: Repl | str, s: str) -> str:
        nonlocal count
        s, n = pattern.subn(repl, s)
        count += n
        return s

    # 1) 모양이 뚜렷한 토큰 — 종류까지 표시한다
    for kind, pat in _TOKEN_PATTERNS:
        text = sub(pat, _token_repl(MASK.format(kind=kind)), text)
    # 2) key=값 꼴의 나머지
    text = sub(_ASSIGN_RE, _assign_repl, text)
    # 3) 복구 코드 줄
    if _RECOVERY_LINE_RE.search(text):
        lines = []
        for line in text.split("\n"):
            if _RECOVERY_LINE_RE.search(line):
                line = sub(_CODE_RE, MASK.format(kind="recovery-code"), line)
            lines.append(line)
        text = "\n".join(lines)
    return text, count


# ── 개인정보 ───────────────────────────────────────────────────────
# 가리지 않는 주소(개인의 것이 아님, 와일드카드 *). 환경변수 CHATLOG_EMAIL_ALLOW 에 쉼표로 더한다.
EMAIL_ALLOW = ("noreply@*", "no-reply@*", "git@*",
               "*@example.com", "*@example.org", "*@example.net",
               "this@*", "return@*",             # Kotlin 라벨(this@MainActivity.finish)
               *(s.strip().lower() for s in os.environ.get("CHATLOG_EMAIL_ALLOW", "").split(",")
                 if s.strip()))

# 앞뒤가 영숫자·점·하이픈이면 버전·해시·식별자의 일부로 본다. 한글은 붙어 있어도 가린다.
_HEAD, _TAIL = r"(?<![0-9A-Za-z_.+-])", r"(?![0-9A-Za-z_-]|\.\d)"
# '@2x.png' 같은 이미지 배율과 'pkg@1.2.3-rc.ab' 같은 버전은 도메인이 아니다.
# diff 의 '+@pytest.fixture' 처럼 기호뿐인 앞부분도 주소가 아니다.
_EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])(?=[._%+-]*[A-Za-z0-9])[A-Za-z0-9._%+-]+"
                       r"@(?!\d+x\.|\d+\.\d)"
                       r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9-])")
_RRN_RE = re.compile(_HEAD + r"\d{6}([- ]?)[1-8]\d{6}" + _TAIL)
_CARD_RE = re.compile(_HEAD + r"(?:\d{13,19}|\d{4}([ -])\d{4}\1\d{4}\1\d{4}(?:\1\d{3})?"
                      r"|\d{4}([ -])\d{6}\2\d{4,5})" + _TAIL)
# 17자리 이상은 유니온페이(62)만 본다. 구글 플레이 앱 번호 같은 19자리가 Luhn 을 우연히 통과한다.
_CARD_BRAND_RE = re.compile(r"4\d{12}(?:\d{3})?|(?:5\d|2[2-7]|35|6\d|9\d)\d{14}|3[47]\d{13}"
                            r"|3[068]\d{12}|62\d{15,17}")
_SEP = r"(?: ?[-.] ?| )?"
# 휴대전화·지역번호·070·050x. 대표번호(15xx·16xx·18xx)와 080 은 개인 번호가 아니라서 뺀다.
# "Tel.02-…" 처럼 쓰므로 앞의 점·하이픈은 그 앞이 숫자일 때만 막는다.
_PHONE_RE = re.compile(r"(?<![0-9A-Za-z_])(?<![0-9][.+-])"
                       r"(?:\+82" + _SEP + r"(?:\(0\)|0)?|82" + _SEP + r"(?=10)|\(?0)"
                       r"(?:1[016789]|2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70|50\d)\)?"
                       + _SEP + r"\d{3,4}" + _SEP + r"\d{4}" + _TAIL)

# 계좌번호는 은행마다 모양이 달라 숫자만으로는 모른다. 은행 이름이나 '계좌' 바로 옆일 때만 본다.
_BANK = r"은행|뱅크|농협|신협|수협|새마을금고|우체국"
_ACCOUNT_NUM = r"(?P<num>\d{10,14}|\d{2,6}(?:-\d{2,8}){1,4})"
_ACCOUNT_RE = re.compile(rf"(?P<keep>(?P<bank>{_BANK}|계좌(?:번호)?|국민|신한|우리|하나|기업)"
                         rf"[가-힣]{{0,2}}[\s:：()]{{0,3}}){_ACCOUNT_NUM}" + _TAIL)
_ACCOUNT_BEFORE_RE = re.compile(_HEAD + _ACCOUNT_NUM
                                + rf"(?=[\s(]{{0,2}}[가-힣]{{0,4}}(?:{_BANK}))")
# 날짜로 시작하는 주문번호(20261229-…), 초·밀리초 타임스탬프
_DATE_LIKE_RE = re.compile(r"(?:19|20)\d\d-?(?:0[1-9]|1[0-2])-?(?:0[1-9]|[12]\d|3[01])"
                           r"|1[5-9]\d{8}(?:\d{3})?$")


def _is_personal_email(m: re.Match[str]) -> bool:
    return not any(fnmatchcase(m.group().lower(), pat) for pat in EMAIL_ALLOW)


def _is_rrn(m: re.Match[str]) -> bool:
    """앞 6자리가 실제 날짜여야 한다. 붙여 쓴 13자리는 타임스탬프와 헷갈려 검증 숫자까지 본다."""
    digits = re.sub(r"\D", "", m.group())
    try:
        datetime.date(2000, int(digits[2:4]), int(digits[4:6]))      # 윤년이라 2월 29일도 통과
    except ValueError:
        return False
    total = sum(int(d) * w for d, w in zip(digits, (2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5)))
    return bool(m.group(1)) or (11 - total % 11) % 10 == int(digits[12])


def _is_card(m: re.Match[str]) -> bool:
    """카드사 번호대·자릿수와 Luhn 검사를 모두 통과해야 한다(주문번호·타임스탬프 오탐 방지)."""
    digits = re.sub(r"\D", "", m.group())
    total = sum(sum(divmod(int(d) * (1 + i % 2), 10)) for i, d in enumerate(reversed(digits)))
    return bool(_CARD_BRAND_RE.fullmatch(digits)) and total % 10 == 0


def _is_account(m: re.Match[str]) -> bool:
    """숫자 10~14자리이고 날짜·타임스탬프가 아니어야 한다. '우리', '하나' 처럼 흔한 말 뒤에서는
    110-123-456789 같이 하이픈이 둘 이상일 때만 본다."""
    num = m.group("num")
    if not 10 <= len(num.replace("-", "")) <= 14 or _DATE_LIKE_RE.match(num):
        return False
    common = m.groupdict().get("bank") in ("국민", "신한", "우리", "하나", "기업")
    return not common or num.count("-") >= 2


# 적용 순서가 곧 우선순위다(전화번호가 든 이메일은 이메일로 센다).
_PERSONAL: list[tuple[str, re.Pattern[str], Callable[[re.Match[str]], bool]]] = [
    ("이메일", _EMAIL_RE, _is_personal_email),
    ("주민등록번호", _RRN_RE, _is_rrn),
    ("카드번호", _CARD_RE, _is_card),
    ("전화번호", _PHONE_RE, lambda _m: True),
    ("계좌번호", _ACCOUNT_RE, _is_account),
    ("계좌번호", _ACCOUNT_BEFORE_RE, _is_account),
]


def mask_personal(text: str) -> tuple[str, Counter[str]]:
    """개인정보를 `[종류]` 로 바꾼 텍스트와 종류별 건수를 돌려준다. 은행 이름(keep)은 남긴다."""
    found: Counter[str] = Counter()
    for kind, pattern, is_real in _PERSONAL:
        def repl(m: re.Match[str], kind: str = kind,
                 is_real: Callable[[re.Match[str]], bool] = is_real) -> str:
            if not is_real(m):
                return m.group()
            found[kind] += 1
            return (m.groupdict().get("keep") or "") + f"[{kind}]"
        text = pattern.sub(repl, text)
    return text, found
