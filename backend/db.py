import os
import mysql.connector
from mysql.connector import Error
from src.logger import get_logger

logger = get_logger("lenskart_ai.db")


def get_db_connection():
    """Create and return a MySQL database connection."""
    try:
        conn = mysql.connector.connect(
            host=os.getenv("MYSQL_HOST", "localhost"),
            port=int(os.getenv("MYSQL_PORT", 3306)),
            user=os.getenv("MYSQL_USER", "root"),
            password=os.getenv("MYSQL_PASSWORD", ""),
            database=os.getenv("MYSQL_DATABASE", "lenskart_tryon"),
        )
        return conn
    except Error as e:
        logger.warning("MySQL unavailable (using fallback catalog): %s", e)
        return None
