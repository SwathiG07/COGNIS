import sqlite3

def get_error():
    conn = sqlite3.connect('data/cognis.db')
    cursor = conn.cursor()
    cursor.execute("SELECT payload_json FROM run_events WHERE event_type='PIPELINE_PARTIAL_SUCCESS' ORDER BY timestamp DESC LIMIT 1")
    row = cursor.fetchone()
    if row:
        print("Error Event:", row[0])
    else:
        print("No PIPELINE_PARTIAL_SUCCESS event found.")

if __name__ == "__main__":
    get_error()
