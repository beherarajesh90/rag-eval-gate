"""Best-effort PII redaction for stored feedback (rag/redact.py)."""

import pytest

from rag.redact import redact


@pytest.mark.parametrize(
    "text, gone, placeholder",
    [
        ("mail me at jane.doe+x@example.co.uk please", "jane.doe+x@example.co.uk", "[email]"),
        ("call +1 (415) 555-0132 now", "555-0132", "[phone]"),
        ("my phone is 98450 12345", "98450 12345", "[phone]"),
        ("card 4111 1111 1111 1111 declined", "4111 1111 1111 1111", "[number]"),
        ("account 123456789012", "123456789012", "[number]"),
        ("server at 203.0.113.45 refuses", "203.0.113.45", "[ip]"),
        ("key sk-proj-abcdEFGH1234ijklMNOP5678 fails", "sk-proj-abcdEFGH1234ijklMNOP5678", "[secret]"),
        ("GROQ gsk_Abc123Def456Ghi789Jkl012 here", "gsk_Abc123Def456Ghi789Jkl012", "[secret]"),
        ("token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U ok",
         "eyJhbGciOiJIUzI1NiJ9", "[secret]"),
    ],
)
def test_redacts_personal_data(text, gone, placeholder):
    out = redact(text)
    assert gone not in out and placeholder in out


@pytest.mark.parametrize(
    "text",
    [
        "Why do I get HTTP 422 on POST /items/{item_id}?",
        "uvicorn main:app --port 8000 --host 127.0.0.1",
        "Docker on 0.0.0.0 and 192.168.1.10 with fastapi 0.115.2",
        "How does Depends(get_current_active_user) work with OAuth2PasswordBearer?",
        "Return status_code=201 and a list of 3 items, timeout 30 seconds",
        "pydantic_settings.BaseSettings with model_config = SettingsConfigDict(env_file='.env')",
        "See docs_src/dependencies/tutorial011.py and docs_src/path_params/tutorial005.py",
        "app.get(get_swagger_ui_oauth2_redirect_html) at /docs/oauth2-redirect",
        "Filter items where created >= 2025-01-01 using a datetime query parameter",
        "https://github.com/OAI/OpenAPI-Specification/blob/main/versions/3.1.0.md",
    ],
)
def test_keeps_technical_text(text):
    assert redact(text) == text
