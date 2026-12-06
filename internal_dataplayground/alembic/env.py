import asyncio
import json
import os

# 1. Import your FastAPI models and secret fetcher
import sys
from logging.config import fileConfig

from alembic import context
from sqlalchemy import engine_from_config, pool
from sqlalchemy.ext.asyncio import create_async_engine

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# from database import get_key

# 2. Point Alembic to your Base metadata
from core.base_model import Base

import core.model_registry  # noqa: F401  (registers all domain models, WO#36)

target_metadata = Base.metadata

# ── Interim guard (WO#49, Ticket C) — remove once models declare their indexes ──
from sqlalchemy import Text
from sqlalchemy.dialects.mysql import LONGTEXT


def include_object(object, name, type_, reflected, compare_to):
    # Ignore indexes that exist in the DB but are not declared on any model.
    if type_ == "index" and reflected and compare_to is None:
        return False
    return True


def compare_type(context, inspected_column, metadata_column,
                 inspected_type, metadata_type):
    # Live LONGTEXT vs model Text() is intentional; everything else: default.
    if isinstance(inspected_type, LONGTEXT) and type(metadata_type) is Text:
        return False
    return None


# this is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# 3. Dynamically build the DB URL using your GCP Secret logic!
# Assuming your secret is named "db_password" - adjust if necessary
mdb_json = json.loads(os.environ.get("MARIA_DB"))
db_url = f"mysql+asyncmy://data_playground:{mdb_json['password']}@db:3306/jobs"
config.set_main_option("sqlalchemy.url", db_url)

# Interpret the config file for Python logging.
# This line sets up loggers basically.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# add your model's MetaData object here
# for 'autogenerate' support
# from myapp import mymodel
# target_metadata = mymodel.Base.metadata
# target_metadata = None

# other values from the config, defined by the needs of env.py,
# can be acquired:
# my_important_option = config.get_main_option("my_important_option")
# ... etc.

def do_run_migrations(connection):
    # This is the line that was missing the metadata link for --autogenerate
    context.configure(
        connection=connection, 
        target_metadata=target_metadata, # Ensure this matches your variable name above
        compare_type=compare_type,
        include_object=include_object,
    )

    with context.begin_transaction():
        context.run_migrations()

def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=compare_type,
        include_object=include_object,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()

async def run_migrations_online():
    """Run migrations in 'online' mode using an async engine."""

    # Use the URL we built dynamically in the previous step
    connectable = create_async_engine(
        config.get_main_option("sqlalchemy.url"),
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        # We use 'run_sync' to bridge the async connection to the sync migration runner
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()

if context.is_offline_mode():
    run_migrations_offline()
else:
    # This is the critical change for Asyncio
    asyncio.run(run_migrations_online())
