import sqlite3
import os
from werkzeug.security import generate_password_hash, check_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "users.db")

def init_db():
    """Initializes the SQLite database with the users table."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def create_user(username, name, password):
    """Creates a new user with a hashed password. Returns True if successful."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        # Prevent storing plain-text passwords
        hashed_pw = generate_password_hash(password)
        c.execute('INSERT INTO users (username, name, password_hash) VALUES (?, ?, ?)', 
                  (username, name, hashed_pw))
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        # Username already exists
        success = False
    finally:
        conn.close()
    return success

def verify_user(username, password):
    """Verifies a user's password. Returns a dictionary with user info if valid, else None."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('SELECT username, name, password_hash FROM users WHERE username = ?', (username,))
    row = c.fetchone()
    conn.close()

    if row:
        db_username, db_name, db_password_hash = row
        if check_password_hash(db_password_hash, password):
            return {"username": db_username, "name": db_name}
            
    return None

# Initialize the db when the module is imported
init_db()
