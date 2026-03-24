import importlib
import os
from types import SimpleNamespace

import pytest


def test_dashscope_embeddings_require_aliyun_api_key():
    # Ensure we don't accidentally use a real key from the environment.
    os.environ["EMBEDDINGS_MODE"] = "dashscope"
    # The repo may have a local backend/.env file; explicitly override with empty.
    os.environ["ALIYUN_API_KEY"] = ""

    import app.core.config as config
    import app.tools.embeddings as embeddings

    importlib.reload(config)
    importlib.reload(embeddings)

    with pytest.raises(ValueError) as exc:
        embeddings.embed_texts(["hello"])

    assert "ALIYUN_API_KEY" in str(exc.value)


def test_dashscope_embeddings_batches_inputs_into_max_10(monkeypatch):
    os.environ["EMBEDDINGS_MODE"] = "dashscope"
    os.environ["ALIYUN_API_KEY"] = "dummy"

    import app.core.config as config
    import app.tools.embeddings as embeddings

    importlib.reload(config)
    importlib.reload(embeddings)

    calls: list[list[str]] = []

    class _FakeEmbeddings:
        def create(self, model, input):
            calls.append(list(input))
            # DashScope embeddings endpoint rejects batches > 10.
            assert len(input) <= 10
            data = [
                SimpleNamespace(index=i, embedding=[int(str(s)[1:])]) for i, s in enumerate(input)
            ]
            return SimpleNamespace(data=data)

    class _FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            self.api_key = api_key
            self.base_url = base_url
            self.embeddings = _FakeEmbeddings()

    monkeypatch.setattr(embeddings, "OpenAI", _FakeOpenAI)

    texts = [f"t{i}" for i in range(23)]
    out = embeddings.embed_texts(texts)

    assert len(out) == 23
    assert out[0] == [0]
    assert out[22] == [22]
    assert [len(c) for c in calls] == [10, 10, 3]

