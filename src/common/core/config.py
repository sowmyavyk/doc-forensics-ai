import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class AppConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    name: str = "DocCheck"
    version: str = "1.0.0"
    environment: str = Field(default="production", validation_alias="APP_ENV")
    debug: bool = Field(default=False, validation_alias="DEBUG")


class ServerConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 4
    reload: bool = False


class DocumentServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    max_file_size_mb: int = 50
    allowed_formats: list[str] = ["jpg", "jpeg", "png", "pdf", "webp"]
    storage_path: str = "./data/uploads"


class ScannerServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    min_resolution: int = 300
    target_resolution: int = 600
    edge_detection_threshold: int = 100
    perspective_correction_enabled: bool = True


class LayoutServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    model_name: str = "microsoft/layoutlmv3-base"
    confidence_threshold: float = 0.7
    text_detection_enabled: bool = True
    handwritten_detection_enabled: bool = True


class TamperServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    model_path: str = "./models/tamper_detector.pt"
    confidence_threshold: float = 0.5
    texture_analysis_enabled: bool = True
    frequency_analysis_enabled: bool = True


class KnowledgeServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    data_path: str = "./data/knowledge_base"
    cache_ttl_seconds: int = 3600


class DecisionServiceConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    weights: dict[str, float] = {
        "tamper_model": 0.35,
        "texture_anomaly": 0.25,
        "ocr_alignment_error": 0.20,
        "logo_mismatch": 0.10,
        "watermark_mismatch": 0.10,
    }
    rejection_threshold: float = 0.6


class MLConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    device: str = "cuda"
    batch_size: int = 8
    num_workers: int = 4


class LoggingConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    level: str = "INFO"
    format: str = "json"
    output: str = "stdout"


class SentryConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    dsn: str = ""
    environment: str = "production"


class DatabaseConfig(BaseSettings):
    model_config = {"extra": "ignore"}
    
    # PostgreSQL configuration
    host: str = "localhost"
    port: int = 5432
    username: str = "doccheck"
    password: str = "doccheck_password"
    name: str = "doccheck"
    
    # Build URL from parts
    @property
    def url(self) -> str:
        return f"postgresql+asyncpg://{self.username}:{self.password}@{self.host}:{self.port}/{self.name}"
    
    @property
    def sync_url(self) -> str:
        return f"postgresql://{self.username}:{self.password}@{self.host}:{self.port}/{self.name}"


class Config(BaseSettings):
    app: AppConfig = AppConfig()
    server: ServerConfig = ServerConfig()
    document_service: DocumentServiceConfig = DocumentServiceConfig()
    scanner_service: ScannerServiceConfig = ScannerServiceConfig()
    layout_service: LayoutServiceConfig = LayoutServiceConfig()
    tamper_service: TamperServiceConfig = TamperServiceConfig()
    knowledge_service: KnowledgeServiceConfig = KnowledgeServiceConfig()
    decision_service: DecisionServiceConfig = DecisionServiceConfig()
    ml: MLConfig = MLConfig()
    logging: LoggingConfig = LoggingConfig()
    sentry: SentryConfig = SentryConfig()
    database: DatabaseConfig = DatabaseConfig()

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"
        case_sensitive = False


@lru_cache
def get_config() -> Config:
    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            config_data = yaml.safe_load(f)
        return Config(**config_data)
    return Config()
