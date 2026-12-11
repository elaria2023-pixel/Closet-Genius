import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(__file__), "wardrobe.db")


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_db():
    connection = get_connection()
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS wardrobe_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                category TEXT NOT NULL,
                dominant_color TEXT,
                color_hex TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        connection.commit()
    finally:
        connection.close()


def add_item(image_path, category, dominant_color=None, color_hex=None):
    connection = get_connection()
    try:
        cursor = connection.execute("""
            INSERT INTO wardrobe_items
            (image_path, category, dominant_color, color_hex)
            VALUES (?, ?, ?, ?)
        """, (image_path, category, dominant_color, color_hex))
        connection.commit()
        return cursor.lastrowid
    finally:
        connection.close()


def get_all_items():
    connection = get_connection()
    try:
        cursor = connection.execute("""
            SELECT * FROM wardrobe_items
            ORDER BY created_at DESC, id DESC
        """)
        return [tuple(row) for row in cursor.fetchall()]
    finally:
        connection.close()


def get_all_items_as_dicts():
    connection = get_connection()
    try:
        cursor = connection.execute("""
            SELECT * FROM wardrobe_items
            ORDER BY created_at DESC, id DESC
        """)
        return [dict(row) for row in cursor.fetchall()]
    finally:
        connection.close()


def delete_item(item_id):
    """Delete one database record and return its saved image path."""
    connection = get_connection()
    try:
        row = connection.execute(
            "SELECT image_path FROM wardrobe_items WHERE id = ?",
            (item_id,)
        ).fetchone()

        if row is None:
            return None

        connection.execute(
            "DELETE FROM wardrobe_items WHERE id = ?",
            (item_id,)
        )
        connection.commit()
        return row["image_path"]
    finally:
        connection.close()
