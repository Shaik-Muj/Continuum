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
    # With a reranker: drop results it scores below this. The scale depends
    # on the model (raw logits for MiniLM). Unset = keep every result.
    RERANK_MIN_SCORE: float | None = None

    # Application
    DEBUG: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Treat "NAME=" as unset, so empty optional settings keep their defaults.
        env_ignore_empty=True,
    )


settings = Settings()