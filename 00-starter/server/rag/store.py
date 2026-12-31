"""Step 4: keep the chunks and their embeddings in Postgres."""

import asyncio
import sys
from threading import Thread

from langchain_postgres import Column, PGEngine, PGVectorStore
from langchain_postgres.v2.hybrid_search_config import HybridSearchConfig
from sqlalchemy.ext.asyncio import create_async_engine

from rag.embeddings import DIMENSIONS, embeddings
from settings import DATABASE_URL

TABLE = "hr_chunks"

# The labels we want to filter on or show. Each gets its own column.
COLUMNS = [
    Column("file", "TEXT", nullable=False),
    Column("title", "TEXT", nullable=False),
    Column("code", "TEXT", nullable=False),
    Column("version", "TEXT", nullable=False),
    Column("effective", "TEXT", nullable=False),
    Column("status", "TEXT", nullable=False),
    Column("access", "TEXT", nullable=False),
    Column("site", "TEXT"),  # empty means every site
    Column("heading", "TEXT", nullable=False),
    Column("page", "INTEGER"),  # PDFs only
]

# One more column, with the words of each chunk, ready for keyword search.
WORDS = HybridSearchConfig(tsv_column="words", tsv_lang="english")

def _make_engine() -> PGEngine:
    if sys.platform == "win32":
        # psycopg async cannot use Windows' default ProactorEventLoop.
        loop = asyncio.SelectorEventLoop()
        Thread(target=loop.run_forever, daemon=True).start()
        return PGEngine.from_engine(create_async_engine(DATABASE_URL), loop=loop)
    return PGEngine.from_connection_string(DATABASE_URL)


engine = _make_engine()


def create_table() -> None:
    engine.init_vectorstore_table(
        TABLE,
        vector_size=DIMENSIONS,
        id_column=Column("id", "TEXT"),
        metadata_columns=COLUMNS,
        hybrid_search_config=WORDS,
    )


def open_store() -> PGVectorStore:
    return PGVectorStore.create_sync(
        engine,
        embeddings,
        TABLE,
        id_column="id",
        metadata_columns=[column.name for column in COLUMNS],
        hybrid_search_config=WORDS,
    )
