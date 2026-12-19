import getpass
import os
import psycopg

def main():
    password = os.environ.get("PGPASSWORD") or getpass.getpass("Enter fraud_app password: ")
    with psycopg.connect(
        host=os.environ.get("PGHOST", "localhost"),
        port=os.environ.get("PGPORT", "5432"),
        dbname=os.environ.get("PGDATABASE", "financial_fraud"),
        user=os.environ.get("PGUSER", "fraud_app"),
        password=password,
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database(), current_user, version()")
            database, user, version = cur.fetchone()
    print("Connection successful!")
    print(f"Database: {database}")
    print(f"User: {user}")
    print(f"Server: {version}")

if __name__ == "__main__":
    main()
