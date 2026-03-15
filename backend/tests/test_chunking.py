import tiktoken


def _make_long_text(n_tokens: int) -> str:
    # Use a stable encoding and build text by decoding a repeated token.
    enc = tiktoken.get_encoding("cl100k_base")
    token = enc.encode("hello")[0]
    return enc.decode([token] * n_tokens)


def test_token_window_split_respects_max_and_overlap():
    from app.ingest.chunking.token_splitter import split_text_by_tokens, get_encoding

    enc = get_encoding()
    text = _make_long_text(1700)
    chunks = split_text_by_tokens(text, max_tokens=600, overlap_tokens=100)

    assert len(chunks) >= 3
    # each chunk within limit
    for c in chunks:
        assert len(enc.encode(c)) <= 600

    # verify 100-token overlap between consecutive chunks
    toks0 = enc.encode(chunks[0])
    toks1 = enc.encode(chunks[1])
    assert toks0[-100:] == toks1[:100]


def test_news_paragraph_chunking_splits_by_paragraph_only():
    from app.ingest.chunking.news_chunker import chunk_news

    text = "para1 line1\npara1 line2\n\npara2 line1\npara2 line2"
    chunks = chunk_news(text, max_tokens=600, overlap_tokens=100)
    assert chunks == ["para1 line1\npara1 line2", "para2 line1\npara2 line2"]


def test_news_long_paragraph_is_token_split():
    from app.ingest.chunking.news_chunker import chunk_news

    text = _make_long_text(1300)
    chunks = chunk_news(text, max_tokens=600, overlap_tokens=100)
    assert len(chunks) >= 3


def test_markdown_h2_chunker_splits_sections_and_token_windows():
    from app.ingest.chunking.markdown_h2_chunker import chunk_markdown_h2, extract_h2_titles

    md = """# Title

## A
short text

## B
""" + _make_long_text(1300)

    titles = extract_h2_titles(md)
    assert titles == ["A", "B"]

    chunks = chunk_markdown_h2(md, max_tokens=600, overlap_tokens=100)
    # section B should be split, so total chunks > 2
    assert len(chunks) > 2
