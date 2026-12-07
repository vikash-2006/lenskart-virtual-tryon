import os
import time
import mysql.connector
from mysql.connector import Error
from src.logger import get_logger

logger = get_logger("lenskart_ai.db")
_DB_RETRY_AFTER = 0.0


def get_db_connection():
    """Create and return a MySQL database connection, failing fast if unreachable."""
    global _DB_RETRY_AFTER
    if time.monotonic() < _DB_RETRY_AFTER:
        return None
    try:
        conn = mysql.connector.connect(
            host=os.getenv("MYSQL_HOST", "localhost"),
            port=int(os.getenv("MYSQL_PORT", 3306)),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "lenskart_tryon"),
            connection_timeout=1,
        )
        _DB_RETRY_AFTER = 0.0
        return conn
    except Error as e:
        _DB_RETRY_AFTER = time.monotonic() + 60.0
        logger.warning("MySQL unavailable (using fallback catalog for 60s): %s", e)
        return None

