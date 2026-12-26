from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "sqlite:///./fraud.db"
    risk_high_threshold: float = 0.75
    risk_medium_threshold: float = 0.45

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
