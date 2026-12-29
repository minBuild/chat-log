"""redact.py 단위 테스트 — 비밀값 마스킹(정밀도 우선: 일반 문장은 건드리지 않는다)."""
import pytest

from redact import mask_personal, redact_text


def test_plain_text_untouched():
    text = "캐시 TTL 은 24시간으로 잡았다. 2026-10-13 에 결정. PAY-123 참고."
    assert redact_text(text) == (text, 0)


def test_masks_known_token_shapes():
    text = ("github ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 와 slack xoxb-1234567890-abcdefghij "
            "aws AKIAIOSFODNN7EXAMPLE "
            "jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.SflKxwRJSMeKKF2QT4fwpM")
    out, n = redact_text(text)
    assert n == 4
    assert "[REDACTED:github]" in out and "[REDACTED:slack]" in out
    assert "[REDACTED:aws]" in out and "[REDACTED:jwt]" in out
    assert "ghp_" not in out and "xoxb-" not in out and "AKIA" not in out


def test_bearer_keeps_prefix_and_private_key_block():
    out, n = redact_text("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123\n"
                         "-----BEGIN PRIVATE KEY-----\nMIIE...\n-----END PRIVATE KEY-----")
    assert n == 2
    assert "Bearer [REDACTED:bearer]" in out
    assert "MIIE" not in out and "[REDACTED:private-key]" in out


def test_assignment_keeps_key_name_masks_value_once():
    out, n = redact_text("GITHUB_TOKEN=ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
                         "password: hunter2secret ELEVEN_API_KEY=0123456789abcdef")
    assert n == 3
    assert out == ("GITHUB_TOKEN=[REDACTED:github] password: [REDACTED:secret] "
                   "ELEVEN_API_KEY=[REDACTED:secret]")     # 토큰 모양은 종류까지, 나머지는 값만


def test_short_values_are_not_secrets():
    text = "token: abc 비밀번호는 바꿨다"
    assert redact_text(text) == (text, 0)


def test_recovery_code_line_only():
    text = "복구 코드: a1b2c-3d4e5 f6g7h-8i9j0\n다음 회의는 2026-10-20 10:00"
    out, n = redact_text(text)
    assert n == 2
    assert out.startswith("복구 코드: [REDACTED:recovery-code] [REDACTED:recovery-code]")
    assert out.endswith("다음 회의는 2026-10-20 10:00")     # 날짜·시간은 그대로


# ── 개인정보 (아래 번호·주소는 모두 지어낸 예시) ───────────────────
@pytest.mark.parametrize("text", [
    "010-1234-5678", "01012345678", "010 1234 5678", "010.1234.5678", "011-234-5678",
    "02-123-4567", "(02) 123-4567", "0212345678", "031-1234-5678", "070-1234-5678",
    "0503-1234-5678", "+82 10-1234-5678", "+821012345678", "+82-(0)10-1234-5678", "821012345678",
])
def test_masks_korean_phone_numbers(text):
    assert mask_personal(f"연락처는 {text}입니다") == ("연락처는 [전화번호]입니다", {"전화번호": 1})
    assert mask_personal(f"Tel.{text}, 끝")[0] == "Tel.[전화번호], 끝"


@pytest.mark.parametrize("text", [
    "버전 1.02.1234.5678 과 v02.1234.5678",                # 버전
    "2026-12-29 09:19:00, 20261229091900, 1766970000123",  # 날짜·타임스탬프
    "sha1 a0102345678bcdef0212345678 와 uuid 01012345-6780-1234-5678-0212345678ab",
    "주문 20261229-010-12345678, 비율 0.0212345678, 010-1234",
    "고객센터 1588-1234, 080-123-4567",                    # 대표번호는 개인 번호가 아니다
])
def test_phone_false_positives(text):
    assert mask_personal(text) == (text, {})


def test_masks_email_but_not_shared_addresses():
    out, found = mask_personal("hong.gd+work@mail.example.co.kr 로 보내고 a_b@shop.test도 참조.")
    assert out == "[이메일] 로 보내고 [이메일]도 참조." and found == {"이메일": 2}
    same = ("noreply@github.com, NoReply@corp.co.kr, user@example.com, git@github.com:me/repo.git, "
            "icon@2x.png, react@18.2.0-rc.ab, @types/node, this@MainActivity.finish, "
            "+@pytest.fixture")                             # diff 에 나온 데코레이터
    assert mask_personal(same) == (same, {})


def test_email_allow_list_is_configurable(monkeypatch):
    import redact
    monkeypatch.setattr(redact, "EMAIL_ALLOW", redact.EMAIL_ALLOW + ("*@mycompany.com",))
    assert mask_personal("help@mycompany.com x@other.com")[0] == "help@mycompany.com [이메일]"


def test_masks_resident_number_with_a_real_date_only():
    assert mask_personal("번호 900101-1234567") == ("번호 [주민등록번호]", {"주민등록번호": 1})
    assert mask_personal("000229 3234567")[0] == "[주민등록번호]"
    # 붙여 쓰면 검증 숫자(끝자리)까지 맞아야 가린다(2099년생이라 실제로는 없는 번호)
    assert mask_personal("9912313234564")[0] == "[주민등록번호]"
    same = "901301-1234567 900231-1234567 900101-9234567 9001011234567 123456-7890123"
    assert mask_personal(same) == (same, {})


def test_masks_card_numbers_that_pass_the_check_digit():
    for card in ("4111 1111 1111 1111", "4111-1111-1111-1111", "4111111111111111",
                 "3782 822463 10005", "5555555555554444", "6200000000000000000"):
        assert mask_personal(f"카드 {card} 결제") == ("카드 [카드번호] 결제", {"카드번호": 1})
    same = ("4111 1111 1111 1112 "                          # Luhn 불일치
            "1766970000123 20261229091900123 "              # 타임스탬프
            "4900000000000000007 "                          # 19자리 앱 번호(Luhn 은 통과)
            "ca-app-pub-4111111111111111 0.4111111111111111 8801234567893")
    assert mask_personal(same) == (same, {})


@pytest.mark.parametrize("before, after", [
    ("토스뱅크 1000-1234-5678 홍길동", "토스뱅크 [계좌번호] 홍길동"),
    ("국민은행 123456-78-901234", "국민은행 [계좌번호]"),
    ("카카오뱅크: 3333-01-1234567", "카카오뱅크: [계좌번호]"),
    ("농협 302-1234-5678-91로 보내줘", "농협 [계좌번호]로 보내줘"),
    ("계좌번호는 110123456789 입니다", "계좌번호는 [계좌번호] 입니다"),
    ("계좌(신한) 110-123-456789", "계좌(신한) [계좌번호]"),
    ("110-123-456789 신한은행", "[계좌번호] 신한은행"),
    ("우리 1002-123-456789", "우리 [계좌번호]"),
])
def test_masks_account_numbers_next_to_a_bank_name(before, after):
    assert mask_personal(before) == (after, {"계좌번호": 1})


@pytest.mark.parametrize("text", [
    "주문번호 110-123-456789, 송장 1000-1234-5678",         # 은행 이름이 없다
    "국민은행 결제 주문 20261229-1234567, 20261229-1234567 국민은행 결제",
    "우리은행 20261229-123456 하나 2026-12-29-0001",        # 날짜로 시작하는 번호
    "카카오뱅크 1766970000 토스뱅크 1766970000123",         # 타임스탬프
    "국민은행 1588-9999, 농협 1.2.3-4567890123",            # 대표번호, 버전
    "하나 1234567890 기업 12-34567890",                     # 흔한 말 뒤의 숫자
    "뱅크 앱 2026-12-29 09:19, 은행 3곳 12개월",
])
def test_account_false_positives(text):
    assert mask_personal(text) == (text, {})


def test_phone_number_next_to_a_bank_name_stays_a_phone_number():
    assert mask_personal("국민은행 02-1234-5678")[0] == "국민은행 [전화번호]"


def test_masking_twice_changes_nothing():
    once, _ = mask_personal("010-1234-5678 a@b.co 900101-1234567 4111111111111111 농협 "
                            "302-1234-5678-91")
    assert mask_personal(once) == (once, {})
