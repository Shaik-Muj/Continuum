from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Database
    DATABASE_URL: str

    # JWT Authentication
    SECRET_KEY: str
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # ChromaDB
    CHROMA_PATH: str = "./chroma"
    CHROMA_COLLECTION: str = "memories"

    # Retrieval
    # Cross-encoder that re-sorts the first search's candidates: a model ID
    # in the local HF cache or a local model folder. Unset = no reranking.
    RERANKER_MODEL: str | None = None
    RERANK_CANDIDATES: int = 20

    # Application
    DEBUG: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


settings = Settings()