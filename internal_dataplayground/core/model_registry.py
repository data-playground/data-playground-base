"""
Single source of truth for "every domain's ORM models are registered
with Base.metadata" (GOVERNANCE §2.4, WO#36). Imported for its side
effects by database.py and alembic/env.py. Add new domains HERE only.
"""
import importlib

DOMAINS_WITH_MODELS = (
    "habits", "blog", "code_intel", "jobs", "finance", "journal",
    "recipes", "workout", "media", "planning", "explorer",
    "nba", "soccer", "medium",
)

for _name in DOMAINS_WITH_MODELS:
    importlib.import_module(f"domains.{_name}.models")
