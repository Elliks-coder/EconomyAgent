import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Secrets must come from environment variables or `.env`, never hardcode them.
    TAVILY_API_KEY: str = ""
    ALIYUN_API_KEY: str = ""
    ALPHA_VANTAGE_API_KEY: str = ""
    FINNHUB_API_KEY: str | None = None

    # DashScope (Aliyun BaiLian) OpenAI-compatible endpoint.
    DASHSCOPE_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    EMBEDDINGS_MODEL: str = "text-embedding-v3"
    # "dashscope" (default) or "local" (deterministic hash embeddings for tests/offline).
    EMBEDDINGS_MODE: str = "dashscope"
    LOCAL_EMBEDDINGS_DIM: int = 256

    # Vector DB (Qdrant)
    QDRANT_URL: str = "http://localhost:6335"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION: str = "fin_deep_research"
    EPISODIC_QDRANT_COLLECTION: str = "research_episodic_memory"

    # Graph DB (Neo4j)
    NEO4J_URI: str = "bolt://localhost:7689"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "economyagent"

    # Postgres (tables for precise query)
    POSTGRES_DSN: str = "postgresql://economyagent:economyagent@localhost:5434/economyagent"

    # Demo data seed (idempotent). Keep disabled for real ingestion unless explicitly enabled.
    DEMO_SEED: bool = False

    # Table description generation
    TABLE_DESC_LLM_FALLBACK: bool = True
    
    # Optional parameters for LLM config
    MODEL_NAME: str = "qwen3-vl-235b-a22b-thinking" # Assuming Aliyun DashScope (qwen-max) is used given the key
    COMPACT_MODEL: str = "qwen3.5-35b-a3b"
    # Relation extraction model (Graph injection)
    REL_EXTRACT_MODEL: str = "qwen3-vl-235b-a22b-thinking"
    MAX_ITERATIONS: int = 3
    DEEP_RESEARCH_MODE: bool = True

    # Artifact storage for Markdown worklogs / reports.
    RESEARCH_ARTIFACTS_DIR: str = "artifacts/research"
    PYTHON_SANDBOX_ARTIFACTS_DIR: str = "artifacts/python_sandbox"
    PYTHON_SANDBOX_IMAGE: str = "economyagent-python-sandbox:latest"
    PYTHON_SANDBOX_TIMEOUT_SECONDS: int = 90
    PYTHON_SANDBOX_MEMORY: str = "1g"
    PYTHON_SANDBOX_CPUS: str = "1.0"
    PYTHON_SANDBOX_NETWORK_ENABLED: bool = False
    RESEARCH_DISABLE_OUTER_TOOL_TIMEOUTS: bool = True
    LLM_TIMEOUT_SECONDS: int = 90
    WORKER_EXECUTION_TIMEOUT_SECONDS: int = 180
    WEB_SEARCH_TIMEOUT_SECONDS: int = 30
    CRAWLER_TIMEOUT_SECONDS: int = 30
    CRAWLER_FETCH_TIMEOUT_SECONDS: int = 10
    CRAWLER_MAX_FETCHES_PER_QUERY: int = 2
    CRAWLER_MAX_CONTENT_CHARS: int = 4000
    CRAWLER_USER_AGENT: str = "EconomyAgentCrawler/1.0 (+https://localhost)"
    FIN_API_HTTP_TIMEOUT_SECONDS: int = 30
    FIN_API_HISTORY_TIMEOUT_SECONDS: int = 10

    # LangSmith observability / datasets
    LANGSMITH_TRACING: bool = False
    LANGSMITH_API_KEY: str = ""
    LANGSMITH_PROJECT: str = "EconomyAgent"
    LANGSMITH_ENDPOINT: str = "https://api.smith.langchain.com"
    LANGSMITH_TRACING_SAMPLING_RATE: float = 1.0

    # --- Retrieval reranking (RRF -> Cross-Encoder -> Time Decay) ---
    # Final contexts inserted into the writer prompt.
    FINAL_CONTEXT_TOP_N: int = 5
    # Number of RRF-fused candidates to feed into the Cross-Encoder.
    RERANK_CANDIDATES_N: int = 50

    # Cross-Encoder reranker (local HuggingFace model by default).
    CROSS_ENCODER_ENABLED: bool = False
    CROSS_ENCODER_MODEL: str = "BAAI/bge-reranker-base"
    CROSS_ENCODER_BATCH_SIZE: int = 8
    CROSS_ENCODER_MAX_LENGTH: int = 512

    # Time decay: Final = S * exp(-lambda * age_days)
    # - Set lambda=0 to disable decay.
    # - If RERANK_TIME_DECAY_TODAY is set (YYYY-MM-DD), use it as "today" (useful for deterministic tests).
    RERANK_TIME_DECAY_LAMBDA: float = 0.0
    RERANK_TIME_DECAY_TODAY: str | None = None

    class Config:
        env_file = ".env"

settings = Settings()
