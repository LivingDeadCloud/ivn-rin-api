from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Service configuration.

    Each field can be overridden by an environment variable with the NER_ prefix
    (e.g. NER_MAX_TEXT_CHARS=2000) or by a .env file in the working directory.
    """

    model_config = SettingsConfigDict(env_prefix="NER_", env_file=".env", extra="ignore")

    hf_model_id: str = "IVN-RIN/MedPsyNIT"
    device: str = "cpu"
    max_text_chars: int = 5000  # protects the service from huge inputs
    stride: int = 128  # overlap (in tokens) between windows for texts > 512 tokens
    log_level: str = "INFO"


# Read once, at import time, and shared by the whole app
settings = Settings()