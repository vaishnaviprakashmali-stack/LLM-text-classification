import sqlite3, time

DB_PATH = "feedback.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT,
        predicted TEXT,
        correct TEXT,
        ts REAL
    )
    """)
    conn.commit()
    conn.close()

def save_feedback(text, predicted, correct):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO feedback (text,predicted,correct,ts) VALUES (?,?,?,?)",
              (text, predicted, correct, time.time()))
    conn.commit()
    conn.close()

def get_feedback_counts():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT predicted, correct, COUNT(*) FROM feedback GROUP BY predicted, correct")
    rows = c.fetchall()
    conn.close()
    pos, neg = 0, 0
    for predicted, correct, cnt in rows:
        if predicted == correct:
            pos += cnt
        else:
            neg += cnt
    return {"positive": pos, "negative": neg}
