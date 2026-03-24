from __future__ import annotations


def test_store_sanitizes_nul_bytes_in_text_and_json():
    import app.research.store as store

    assert store._sanitize_text("abc\x00def") == "abcdef"
    assert store._sanitize_json_value(
        {
            "title\x00": "hello\x00world",
            "nested": ["a\x00", {"b": "c\x00d"}],
        }
    ) == {
        "title": "helloworld",
        "nested": ["a", {"b": "cd"}],
    }
