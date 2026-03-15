from langchain_openai import ChatOpenAI
from app.core.config import settings

# Since Aliyun BaiLian provides an OpenAI-compatible API, we can use ChatOpenAI
def get_llm(temperature: float = 0.1, max_retries: int = 3, model: str | None = None):
    return ChatOpenAI(
        api_key=settings.ALIYUN_API_KEY,
        base_url=settings.DASHSCOPE_BASE_URL,
        model=(model or settings.MODEL_NAME),
        temperature=temperature,
        max_retries=max_retries,
    )
