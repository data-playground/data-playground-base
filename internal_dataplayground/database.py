import os
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from google.cloud import secretmanager
from fastapi import HTTPException
import json
from pydantic_settings import BaseSettings, SettingsConfigDict
from gcp_secrets import get_key  # ← now imported, not defined here

import core.model_registry  # noqa: F401  (registers all domain models, WO#36)


# Re-export so existing callers of `from database import get_key` still work
__all__ = ["get_key", "init_db", "get_db", "Settings", "settings"]

class Settings(BaseSettings):
    app_env: str = "local"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore DB_ROOT_PASSWORD etc. — we don't need them here
    )

settings = Settings()

# Initialization (Variables will be set during FastAPI lifespan)
engine = None
async_session = None

async def init_db():
    global engine, async_session
    # Assuming your secret name is "db_password"
    mdb_json = json.loads(os.environ.get("MARIA_DB"))
    
    db_host = "db" if settings.app_env == "production" else "localhost"

    db_url = f"mysql+asyncmy://data_playground:{mdb_json['password']}@{db_host}:3306/jobs"

    # Pooled connections can be closed by the server or the network while idle.
    # pool_pre_ping tests a connection at checkout and replaces it if dead;
    # pool_recycle retires connections older than 30 minutes.
    # Neither setting covers a connection that dies in the middle of a query.
    engine = create_async_engine(
        db_url,
        echo=(settings.app_env == "local"),
        pool_pre_ping=True,
        pool_recycle=1800,
    )
    async_session = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)

    print(f"[Life OS] Environment: {settings.app_env.upper()} | DB host: {db_host} | Connected ✅")

# Dependency to get database session
async def get_db():
    if async_session is None:
        raise HTTPException(status_code=500, detail="Database not initialized")
    async with async_session() as session:
        yield session
