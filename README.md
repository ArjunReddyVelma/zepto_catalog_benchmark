# Zepto Catalog Benchmark Project

This project contains a competitive intelligence data pipeline to scrape, clean, convert, and store catalog-style pricing and availability data from `books.toscrape.com`.

## Project Structure

- `data_pipeline/`: Contains the code, database, and documentation for the data pipeline.
  - `scrape_and_load.py`: Scrapes product data, cleans fields, computes conversions, and loads them into a SQLite database.
  - `query_db.py`: Executes analytical SQL queries and verifies data equivalence using pandas.
  - `db.sqlite`: SQLite database.
  - `README.md`: Detailed module documentation and decisions.
