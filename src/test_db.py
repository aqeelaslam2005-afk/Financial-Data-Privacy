import getpass
import psycopg

password = getpass.getpass("Enter fraud_app password: ")

try:
    with psycopg.connect(
        host="localhost",
        port=5432,
        dbname="financial_fraud",
        user="fraud_app",
        password=password
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT current_database(),
                       current_user,
                       version();
            """)
            result = cur.fetchone()

            print("\nConnection successful!")
            print("Database:", result[0])
            print("User:", result[1])
            print("Server:", result[2].split(",")[0])

except Exception as error:
    print("\nConnection failed:", error)
