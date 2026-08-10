import re
import os
import sqlite3
import requests
from bs4 import BeautifulSoup
import numpy as np

# Baseline exchange rate: 1 GBP = 105.50 INR
INR_CONVERSION_RATE = 105.50
BASE_URL = "http://books.toscrape.com/"

def fetch_html(url):
    """Fetches HTML content from a URL with error handling."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return response.text
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return None

def get_categories(home_html):
    """Parses the homepage and extracts category names and absolute URLs."""
    soup = BeautifulSoup(home_html, "html.parser")
    categories = []
    
    # Locate the sidebar categories div
    side_categories = soup.find("div", class_="side_categories")
    if not side_categories:
        print("Could not find side_categories div.")
        return categories
    
    # The first ul is the main list, its nested ul contains the individual categories
    main_ul = side_categories.find("ul")
    if not main_ul:
        return categories
        
    nested_ul = main_ul.find("ul")
    if not nested_ul:
        return categories
        
    for li in nested_ul.find_all("li"):
        a_tag = li.find("a")
        if a_tag:
            name = a_tag.text.strip()
            href = a_tag["href"]
            # Resolve relative link to absolute URL
            absolute_url = BASE_URL + href
            categories.append({"name": name, "url": absolute_url})
            
    return categories

def parse_rating(rating_classes):
    """Maps rating text class to integer (1-5)."""
    rating_map = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5
    }
    for val in rating_classes:
        val_lower = val.lower()
        if val_lower in rating_map:
            return rating_map[val_lower]
    return None

def scrape_category_books(category_url, category_name):
    """Scrapes all books under a specific category, handling pagination."""
    books = []
    current_url = category_url
    
    while current_url:
        print(f"Scraping page: {current_url} for category '{category_name}'")
        html = fetch_html(current_url)
        if not html:
            break
            
        soup = BeautifulSoup(html, "html.parser")
        product_pods = soup.find_all("article", class_="product_pod")
        
        for pod in product_pods:
            # 1. Title
            # The title attribute of the image or the anchor contains the full title
            title_tag = pod.find("h3").find("a") if pod.find("h3") else None
            title = title_tag["title"] if title_tag and title_tag.has_attr("title") else None
            if not title and title_tag:
                title = title_tag.text.strip()
                
            # 2. Price GBP (raw string, e.g., £51.77)
            price_tag = pod.find("p", class_="price_color")
            price_raw = price_tag.text.strip() if price_tag else None
            
            # 3. Rating text
            rating_tag = pod.find("p", class_="star-rating")
            rating_classes = rating_tag["class"] if rating_tag and rating_tag.has_attr("class") else []
            rating_raw = None
            for c in rating_classes:
                if c != "star-rating":
                    rating_raw = c
                    break
            
            # 4. Availability
            availability_tag = pod.find("p", class_="instock availability")
            availability_raw = availability_tag.text.strip() if availability_tag else None
            
            books.append({
                "title": title,
                "price_raw": price_raw,
                "rating_raw": rating_raw,
                "availability_raw": availability_raw,
                "category": category_name
            })
            
        # Check for pagination: next page link
        # Category page next link href looks like "page-2.html"
        next_tag = soup.find("li", class_="next")
        if next_tag and next_tag.find("a"):
            next_href = next_tag.find("a")["href"]
            # Resolve relative link
            # For category page: current_url is like ".../category/books/mystery_3/index.html"
            # next_href is like "page-2.html"
            base_dir = current_url.rsplit("/", 1)[0]
            current_url = f"{base_dir}/{next_href}"
        else:
            current_url = None
            
    return books

def clean_data(raw_books):
    """Cleans and converts raw scraped book fields."""
    cleaned_books = []
    
    # We will first collect list of successfully parsed numeric fields for median-imputation
    valid_prices = []
    valid_ratings = []
    
    # First pass: parse fields and flag parsing issues
    parsed_books = []
    for b in raw_books:
        # Title check: if no title, we drop it immediately as it's an invalid row
        if not b["title"]:
            print(f"Skipping row with missing title: {b}")
            continue
            
        # Clean price_gbp
        price_gbp = None
        if b["price_raw"]:
            # Extract number
            match = re.search(r"[\d\.]+", b["price_raw"])
            if match:
                try:
                    price_gbp = float(match.group())
                    valid_prices.append(price_gbp)
                except ValueError:
                    pass
                    
        # Clean rating
        rating = None
        if b["rating_raw"]:
            rating = parse_rating([b["rating_raw"]])
            if rating is not None:
                valid_ratings.append(rating)
                
        # Clean availability (in_stock)
        in_stock = 0
        if b["availability_raw"]:
            in_stock = 1 if "in stock" in b["availability_raw"].lower() else 0
            
        parsed_books.append({
            "title": b["title"],
            "price_gbp": price_gbp,
            "rating": rating,
            "in_stock": in_stock,
            "category": b["category"]
        })
        
    # Calculate medians for imputation
    median_price = float(np.median(valid_prices)) if valid_prices else 25.0
    median_rating = int(np.median(valid_ratings)) if valid_ratings else 3
    
    print(f"Imputation thresholds - Median Price: {median_price:.2f} GBP, Median Rating: {median_rating}")
    
    # Second pass: apply median imputation for missing/malformed numbers
    for pb in parsed_books:
        if pb["price_gbp"] is None:
            print(f"Imputing price for book '{pb['title']}' with median: {median_price:.2f}")
            pb["price_gbp"] = median_price
            
        if pb["rating"] is None:
            print(f"Imputing rating for book '{pb['title']}' with median: {median_rating}")
            pb["rating"] = median_rating
            
        # Enrich: Convert price_gbp to price_inr using fixed rate
        pb["price_inr"] = round(pb["price_gbp"] * INR_CONVERSION_RATE, 2)
        cleaned_books.append(pb)
        
    return cleaned_books

def save_to_sqlite(books_data, db_path):
    """Saves the cleaned and converted data to SQLite database with normalized schema."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Enable foreign keys support
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # Create normalized tables
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS categories (
        category_id INTEGER PRIMARY KEY AUTOINCREMENT,
        category_name TEXT UNIQUE NOT NULL
    );
    """)
    
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS books (
        book_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        price_gbp REAL NOT NULL,
        price_inr REAL NOT NULL,
        rating INTEGER NOT NULL,
        in_stock INTEGER NOT NULL,
        category_id INTEGER NOT NULL,
        FOREIGN KEY (category_id) REFERENCES categories(category_id)
    );
    """)
    
    # Insert categories
    unique_categories = sorted(list(set(b["category"] for b in books_data)))
    category_map = {}
    for cat_name in unique_categories:
        try:
            cursor.execute("INSERT OR IGNORE INTO categories (category_name) VALUES (?);", (cat_name,))
        except Exception as e:
            print(f"Error inserting category {cat_name}: {e}")
            
        # Fetch category_id
        cursor.execute("SELECT category_id FROM categories WHERE category_name = ?;", (cat_name,))
        cat_id = cursor.fetchone()[0]
        category_map[cat_name] = cat_id
        
    print(f"Mapped {len(category_map)} categories to database IDs.")
    
    # Insert books
    books_inserted = 0
    for b in books_data:
        cat_id = category_map[b["category"]]
        try:
            cursor.execute("""
            INSERT INTO books (title, price_gbp, price_inr, rating, in_stock, category_id)
            VALUES (?, ?, ?, ?, ?, ?);
            """, (b["title"], b["price_gbp"], b["price_inr"], b["rating"], b["in_stock"], cat_id))
            books_inserted += 1
        except Exception as e:
            print(f"Error inserting book '{b['title']}': {e}")
            
    conn.commit()
    conn.close()
    print(f"Successfully inserted {books_inserted} books into SQLite database at '{db_path}'.")

def main():
    print("Fetching homepage list of categories...")
    home_html = fetch_html(BASE_URL + "index.html")
    if not home_html:
        print("Failed to fetch homepage. Exiting.")
        return
        
    categories = get_categories(home_html)
    print(f"Found {len(categories)} categories in total.")
    
    # We need to scrape at least 3 categories and get at least 60 books total.
    # The first 3 categories are:
    # 1. Travel
    # 2. Mystery
    # 3. Historical Fiction
    target_categories = categories[:3]
    print(f"Targeting categories for scraping: {[c['name'] for c in target_categories]}")
    
    raw_books = []
    for cat in target_categories:
        cat_books = scrape_category_books(cat["url"], cat["name"])
        raw_books.extend(cat_books)
        
    print(f"Scraped {len(raw_books)} raw book listings in total.")
    
    # Clean and enrich
    cleaned_books = clean_data(raw_books)
    print(f"Cleaned and enriched {len(cleaned_books)} books.")
    
    # Save to SQLite database
    db_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(db_dir, "db.sqlite")
    save_to_sqlite(cleaned_books, db_path)

if __name__ == "__main__":
    main()
