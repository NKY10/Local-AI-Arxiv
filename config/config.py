import os
from dataclasses import dataclass

# optional dotenv support
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


@dataclass
class Settings:
    # Database
    DB_URI: str = os.getenv("DB_URI", "arxivDB")

    # LanceDB embedding provider/model
    LANCEDB_EMBED_PROVIDER: str = os.getenv("LANCEDB_EMBED_PROVIDER", "ollama")
    LANCEDB_EMBED_MODEL: str = os.getenv("LANCEDB_EMBED_MODEL", "bge-m3:latest")

    # LLM credentials
    SILICONFLOW_API_KEY: str | None = os.getenv("SILICONFLOW_API_KEY")
    ZHIPUAI_API_KEY: str | None = os.getenv("ZHIPUAI_API_KEY")
    MODELSCOPE_API_KEY: str | None = os.getenv("MODELSCOPE_API_KEY")

    # LLM base urls (mostly fixed)
    SILICONFLOW_BASE_URL: str = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    ZHIPUAI_BASE_URL: str = os.getenv("ZHIPUAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/")
    MODELSCOPE_BASE_URL: str = os.getenv("MODELSCOPE_BASE_URL", "https://api-inference.modelscope.cn/v1")

    # UI/Server
    GRADIO_SERVER_NAME: str = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")

    # 主题
    PAPER_THEME: str = os.getenv("PAPER_THEME", "大语言模型")

settings = Settings()