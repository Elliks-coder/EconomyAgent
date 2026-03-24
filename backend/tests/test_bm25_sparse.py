def test_normalize_for_bm25_lowercases_ascii():
    from app.tools.bm25_sparse import normalize_for_bm25

    assert normalize_for_bm25("Tesla Supply Chain") == "tesla supply chain"


def test_normalize_for_bm25_splits_chinese_into_space_tokens():
    from app.tools.bm25_sparse import normalize_for_bm25

    out = normalize_for_bm25("比亚迪年度报告")
    assert isinstance(out, str)
    assert " " in out
    assert len(out.split()) >= 2


def test_bm25_embed_texts_returns_sparse_vectors():
    from app.tools.bm25_sparse import bm25_embed_texts

    vecs = bm25_embed_texts(["tesla supply chain"])
    assert len(vecs) == 1
    v = vecs[0]
    assert len(v.indices) == len(v.values)
    assert len(v.indices) > 0

