"""
Quick migration script to add user_id column to registrations table
Run this once to fix the database schema
"""
import sqlite3

DATABASE = 'registrations.db'

def migrate_database():
    """Add user_id column to registrations table if it doesn't exist"""
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    
    try:
        # Check if user_id column exists
        cursor.execute("PRAGMA table_info(registrations)")
        columns = [column[1] for column in cursor.fetchall()]
        
        if 'user_id' not in columns:
            print("[MIGRATION] Adding user_id column to registrations table...")
            cursor.execute('''
                ALTER TABLE registrations 
                ADD COLUMN user_id INTEGER
            ''')
            conn.commit()
            print("[OK] Migration completed: user_id column added successfully!")
        else:
            print("[INFO] user_id column already exists. No migration needed.")
            
    except sqlite3.Error as e:
        print(f"[ERROR] Migration failed: {e}")
        conn.rollback()
    finally:
        conn.close()

if __name__ == '__main__':
    print("=" * 60)
    print("Database Migration Script")
    print("=" * 60)
    migrate_database()







