import os
import sqlite3
import pandas as pd

# Path to the database file
DB_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(DB_DIR, "db.sqlite")

def run_queries():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    print("=" * 60)
    print("EXECUTING SQL QUERIES AGAINST SQLITE DATABASE")
    print("=" * 60)
    
    # Query 1: SELECT & WHERE
    # Find all books that are in stock and have a rating of 5.
    q1 = """
    SELECT book_id, title, price_gbp, rating, in_stock
    FROM books
    WHERE rating = 5 AND in_stock = 1
    LIMIT 5;
    """
    print("\n[Query 1] SELECT/WHERE: In-stock books with a rating of 5 (Limit 5)")
    cursor.execute(q1)
    for row in cursor.fetchall():
        print(row)
        
    # Query 2: ORDER BY & LIMIT
    # Get the 5 cheapest books.
    q2 = """
    SELECT book_id, title, price_gbp
    FROM books
    ORDER BY price_gbp ASC
    LIMIT 5;
    """
    print("\n[Query 2] ORDER BY/LIMIT: 5 cheapest books")
    cursor.execute(q2)
    for row in cursor.fetchall():
        print(row)
        
    # Query 3: DISTINCT
    # Get all distinct category names that have books.
    q3 = """
    SELECT DISTINCT c.category_name
    FROM books b
    JOIN categories c ON b.category_id = c.category_id;
    """
    print("\n[Query 3] DISTINCT: Distinct category names that have books")
    cursor.execute(q3)
    for row in cursor.fetchall():
        print(row)
        
    # Query 4: BETWEEN
    # Get books priced between 25.00 and 35.00 GBP (Limit 5).
    q4 = """
    SELECT book_id, title, price_gbp
    FROM books
    WHERE price_gbp BETWEEN 25.00 AND 35.00
    LIMIT 5;
    """
    print("\n[Query 4] BETWEEN: Books with price between 25.00 and 35.00 GBP (Limit 5)")
    cursor.execute(q4)
    for row in cursor.fetchall():
        print(row)
        
    # Query 5: JOIN
    # Retrieve top 10 highest-rated books across categories, showing category name.
    # Sorted by rating (descending) and price_gbp (ascending) for tie-breaker.
    q5 = """
    SELECT b.book_id, b.title, b.rating, b.price_gbp, c.category_name
    FROM books b
    JOIN categories c ON b.category_id = c.category_id
    ORDER BY b.rating DESC, b.price_gbp ASC
    LIMIT 10;
    """
    print("\n[Query 5] JOIN: Top 10 highest-rated books across categories with category name")
    cursor.execute(q5)
    for row in cursor.fetchall():
        print(row)
        
    print("\n" + "=" * 60)
    print("PANDAS COMPARISON AND VERIFICATION")
    print("=" * 60)
    
    # Pandas Verification
    # 1. Read Query 4 and Query 5 directly into DataFrames using pd.read_sql
    df_q4_sql = pd.read_sql(q4, conn)
    df_q5_sql = pd.read_sql(q5, conn)
    
    print("\n[Pandas read_sql] Query 5 (SQL JOIN) results loaded into DataFrame:")
    print(df_q5_sql)
    
    # 2. In-memory pd.merge reproduction of Query 5
    # Read raw books and categories tables
    df_books = pd.read_sql("SELECT * FROM books;", conn)
    df_categories = pd.read_sql("SELECT * FROM categories;", conn)
    
    # Perform Pandas merge (equivalent to JOIN on category_id)
    df_merged = pd.merge(df_books, df_categories, on="category_id")
    
    # Clean up, sort, select columns and limit to match the SQL query exactly
    df_q5_pandas = df_merged[
        ["book_id", "title", "rating", "price_gbp", "category_name"]
    ].sort_values(
        by=["rating", "price_gbp"], 
        ascending=[False, True]
    ).head(10).reset_index(drop=True)
    
    print("\n[Pandas merge] Recreated in-memory pd.merge results:")
    print(df_q5_pandas)
    
    # 3. Equivalence assertion check
    # We compare the shape and values of both dataframes
    # We align indexes for equivalence comparison
    df_q5_sql_sorted = df_q5_sql.reset_index(drop=True)
    
    try:
        pd.testing.assert_frame_equal(df_q5_sql_sorted, df_q5_pandas, check_dtype=False)
        print("\nSUCCESS: Both SQL JOIN and Pandas in-memory pd.merge outputs are IDENTICAL!")
    except AssertionError as e:
        print("\nFAILURE: Outputs differ!")
        print(e)
        
    conn.close()

if __name__ == "__main__":
    run_queries()
