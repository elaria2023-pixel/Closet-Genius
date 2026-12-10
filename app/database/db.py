
import sqlite3
import os

DB_PATH = os.path.join(
    os.path.dirname(__file__),
    "wardrobe.db"
)


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_db():
    """
    Create the wardrobe table if it does not exist.
    """
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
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
    connection.close()


def add_item(image_path, category, dominant_color=None, color_hex=None):
    """
    Save a clothing item in the wardrobe database.
    """
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO wardrobe_items
        (image_path, category, dominant_color, color_hex)
        VALUES (?, ?, ?, ?)
    """, (image_path, category, dominant_color, color_hex))

    connection.commit()
    item_id = cursor.lastrowid
    connection.close()

    return item_id


def get_all_items():
    """
    Retrieve all clothing items from the wardrobe.
    """
    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM wardrobe_items
        ORDER BY created_at DESC
    """)

    items = cursor.fetchall()
    connection.close()

    return items


def get_all_items_as_dicts():
    """
    Retrieve all wardrobe items as dictionaries.
    """

    connection = get_connection()
    connection.row_factory = sqlite3.Row

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM wardrobe_items
        ORDER BY created_at DESC
    """)

    items = [
        dict(row) for row in cursor.fetchall()
    ]

    connection.close()

    return items
