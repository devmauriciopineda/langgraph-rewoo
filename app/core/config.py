from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    # Google GenAI
    google_api_key: str

    # Tavily
    tavily_api_key: str


settings = Settings()
