import atexit
import os
import threading

from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg_pool import ConnectionPool

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]

_pool: ConnectionPool | None = None
_lock = threading.Lock()


def _configure(conn) -> None:
    register_vector(conn)
    conn.commit()          # the pool requires connections to be idle after configuring


def get_conn():
    """Use as `with get_conn() as conn:`. Commits on success, then returns the connection to the pool."""
    global _pool
    if _pool is None:
        with _lock:
            if _pool is None:
                _pool = ConnectionPool(
                    DATABASE_URL, min_size=1, max_size=int(os.getenv("DB_POOL_MAX", "10")),
                    configure=_configure, open=True,
                )
    return _pool.connection()


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


atexit.register(close_pool)