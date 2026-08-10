# Data Pipeline Module

This module contains a competitive intelligence data pipeline to scrape, clean, enrich, and store catalog-style pricing and availability data from [books.toscrape.com](http://books.toscrape.com/).

## Requirements and Installation

To run this module, you need Python 3 installed. You can install the required packages using pip:

```bash
pip3 install requests beautifulsoup4 pandas numpy
```

## Running the Pipeline

1. **Scrape and Load to Database**:
   Runs the scraping, cleaning, conversion, and loads data into SQLite.
   ```bash
   python3 data_pipeline/scrape_and_load.py
   ```
   This will generate `data_pipeline/db.sqlite` containing all scraped data.

2. **Query and Verify**:
   Executes analytical SQL queries and verifies in-memory `pd.merge` equivalence.
   ```bash
   python3 data_pipeline/query_db.py
   ```

---

## Design and Implementation Decisions

### 1. Scraping Strategy
We scraped three categories from the sidebar:
- **Travel** (19 books)
- **Mystery** (32 books)
- **Historical Fiction** (26 books)

This yields a total dataset of **69 books** (satisfying the requirement of $\ge 60$ books).
Scraping by category pages is much more efficient than scraping the general listing page because it allows us to assign category names to the items directly without having to fetch the product detail page for every single book.

### 2. Cleaning and Parsing Decisions
- **Price**: We stripped the currency symbol (`£`) and cast the value to a `float` column (`price_gbp`).
- **Rating**: We parsed the textual star ratings (`One` ... `Five`) from the HTML element's classes and mapped them to integers `1`–`5`.
- **Availability**: We parsed the text (e.g. `In stock`) to verify if the substring `"in stock"` is present, creating a boolean/integer column `in_stock` (0 or 1).
- **Error Handling**: If a row misses the title, we drop it immediately as it is an invalid record. If numeric fields (`price` or `rating`) fail to parse due to unexpected formatting, we handle them via **median-imputation** using the median of successfully parsed records. This ensures pipeline resilience against formatting changes while preserving overall dataset distributions.

### 3. Currency Enrichment
- We converted the price to INR using the project's baseline conversion rate: **`1 GBP = 105.50 INR`**.
- This is a fixed assignment constant requiring no date lookup or API access.

---

## Database Schema Design

The SQLite database (`db.sqlite`) implements a normalized two-table layout with a primary/foreign key relationship:

### Table `categories`
- `category_id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `category_name` (TEXT UNIQUE NOT NULL)

### Table `books`
- `book_id` (INTEGER PRIMARY KEY AUTOINCREMENT)
- `title` (TEXT NOT NULL)
- `price_gbp` (REAL NOT NULL)
- `price_inr` (REAL NOT NULL)
- `rating` (INTEGER NOT NULL)
- `in_stock` (INTEGER NOT NULL)
- `category_id` (INTEGER REFERENCES categories(category_id))

---

## Query Output Demonstration

Below are the printed outputs of the queries executed in `query_db.py`:

### Query 1: SELECT / WHERE (In-Stock & 5-Star Rating)
```sql
SELECT book_id, title, price_gbp, rating, in_stock
FROM books
WHERE rating = 5 AND in_stock = 1
LIMIT 5;
```
**Output:**
```python
(11, '1,000 Places to See Before You Die', 26.08, 5, 1)
(20, 'A Time of Torment (Charlie Parker #14)', 48.35, 5, 1)
(29, 'What Happened on Beale Street (Secrets of the South Mysteries #2)', 25.37, 5, 1)
(30, "The Bachelor Girl's Guide to Murder (Herringford and Watts Mysteries #1)", 52.3, 5, 1)
(34, 'The Silkworm (Cormoran Strike #2)', 23.05, 5, 1)
```

### Query 2: ORDER BY & LIMIT (Cheapest Books)
```sql
SELECT book_id, title, price_gbp
FROM books
ORDER BY price_gbp ASC
LIMIT 5;
```
**Output:**
```python
(19, 'Tastes Like Fear (DI Marnie Rome #3)', 10.69)
(25, 'Hide Away (Eve Duncan #20)', 11.84)
(40, 'The Girl You Lost', 12.29)
(28, 'Playing with Fire', 13.71)
(18, 'That Darkness (Gardiner and Renner #1)', 13.92)
```

### Query 3: DISTINCT (Distinct Categories)
```sql
SELECT DISTINCT c.category_name
FROM books b
JOIN categories c ON b.category_id = c.category_id;
```
**Output:**
```python
('Travel',)
('Mystery',)
('Historical Fiction',)
```

### Query 4: BETWEEN (Priced 25.00–35.00 GBP)
```sql
SELECT book_id, title, price_gbp
FROM books
WHERE price_gbp BETWEEN 25.00 AND 35.00
LIMIT 5;
```
**Output:**
```python
(7, 'The Great Railway Bazaar', 30.54)
(11, '1,000 Places to See Before You Die', 26.08)
(22, 'Poisonous (Max Revere Novels #3)', 26.8)
(27, 'The Widow', 27.26)
(29, 'What Happened on Beale Street (Secrets of the South Mysteries #2)', 25.37)
```

### Query 5: JOIN (Top 10 Highest-Rated Books with Category Name)
```sql
SELECT b.book_id, b.title, b.rating, b.price_gbp, c.category_name
FROM books b
JOIN categories c ON b.category_id = c.category_id
ORDER BY b.rating DESC, b.price_gbp ASC
LIMIT 10;
```
**Output:**
```python
(40, 'The Girl You Lost', 5, 12.29, 'Mystery')
(69, "A Spy's Devotion (The Regency Spies of London #1)", 5, 16.97, 'Historical Fiction')
(64, 'Between Shades of Gray', 5, 20.79, 'Historical Fiction')
(59, 'Voyager (Outlander #3)', 5, 21.07, 'Historical Fiction')
(34, 'The Silkworm (Cormoran Strike #2)', 5, 23.05, 'Mystery')
(29, 'What Happened on Beale Street (Secrets of the South Mysteries #2)', 5, 25.37, 'Mystery')
(11, '1,000 Places to See Before You Die', 5, 26.08, 'Travel')
(57, 'The Passion of Dolssa', 5, 28.32, 'Historical Fiction')
(48, 'Mrs. Houdini', 5, 30.25, 'Historical Fiction')
(60, 'The Red Tent', 5, 35.66, 'Historical Fiction')
```

---

## Pandas Verification Results

`query_db.py` fetches the raw tables individually, merges them using `pd.merge()`, cleans/orders the data in pandas, and verifies equivalence against the SQL JOIN output.

### Side-by-Side Verification DataFrames:

```
[Pandas read_sql] Query 5 (SQL JOIN) results loaded into DataFrame:
   book_id                                              title  rating  price_gbp       category_name
0       40                                  The Girl You Lost       5      12.29             Mystery
1       69  A Spy's Devotion (The Regency Spies of London #1)       5      16.97  Historical Fiction
2       64                             Between Shades of Gray       5      20.79  Historical Fiction
3       59                             Voyager (Outlander #3)       5      21.07  Historical Fiction
4       34                  The Silkworm (Cormoran Strike #2)       5      23.05             Mystery
5       29  What Happened on Beale Street (Secrets of the ...       5      25.37             Mystery
6       11                 1,000 Places to See Before You Die       5      26.08              Travel
7       57                              The Passion of Dolssa       5      28.32  Historical Fiction
8       48                                       Mrs. Houdini       5      30.25  Historical Fiction
9       60                                       The Red Tent       5      35.66  Historical Fiction

[Pandas merge] Recreated in-memory pd.merge results:
   book_id                                              title  rating  price_gbp       category_name
0       40                                  The Girl You Lost       5      12.29             Mystery
1       69  A Spy's Devotion (The Regency Spies of London #1)       5      16.97  Historical Fiction
2       64                             Between Shades of Gray       5      20.79  Historical Fiction
3       59                             Voyager (Outlander #3)       5      21.07  Historical Fiction
4       34                  The Silkworm (Cormoran Strike #2)       5      23.05             Mystery
5       29  What Happened on Beale Street (Secrets of the ...       5      25.37             Mystery
6       11                 1,000 Places to See Before You Die       5      26.08              Travel
7       57                              The Passion of Dolssa       5      28.32  Historical Fiction
8       48                                       Mrs. Houdini       5      30.25  Historical Fiction
9       60                                       The Red Tent       5      35.66  Historical Fiction

SUCCESS: Both SQL JOIN and Pandas in-memory pd.merge outputs are IDENTICAL!
```
