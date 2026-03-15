import importlib
import os

import pytest


def test_dashscope_embeddings_require_aliyun_api_key():
    # Ensure we don't accidentally use a real key from the environment.
    os.environ["EMBEDDINGS_MODE"] = "dashscope"
    os.environ.pop("ALIYUN_API_KEY", None)

    import app.core.config as config
    import app.tools.embeddings as embeddings

    importlib.reload(config)
    importlib.reload(embeddings)

    with pytest.raises(ValueError) as exc:
        embeddings.embed_texts(["hello"])

    assert "ALIYUN_API_KEY" in str(exc.value)

