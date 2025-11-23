"""
NIPS Paper Scraper and Database Populator
Fetches conference papers from NIPS 2024 and stores them in MongoDB
"""

from bs4 import BeautifulSoup
import requests
import pymongo
from typing import List, Dict


def fetch_paper_listings(target_url: str) -> BeautifulSoup:
    """
    Retrieve HTML content from the specified URL
    
    Args:
        target_url: Web address to scrape
        
    Returns:
        Parsed HTML document
    """
    http_response = requests.get(target_url)
    return BeautifulSoup(http_response.content, "html.parser")


def extract_paper_metadata(parsed_html: BeautifulSoup, domain: str) -> List[Dict]:
    """
    Parse paper information from HTML structure
    
    Args:
        parsed_html: BeautifulSoup object containing page content
        domain: Base URL for constructing full links
        
    Returns:
        List of dictionaries containing paper details
    """
    paper_records = []
    
    # Skip first two list items (typically navigation/header elements)
    paper_items = parsed_html.find_all("li")[2:]
    
    for item in paper_items:
        anchor_tag = item.find("a")
        author_tag = item.find("i")
        
        if anchor_tag and author_tag:
            paper_title = anchor_tag.get_text(strip=True)
            paper_url = domain + anchor_tag.get("href", "")
            
            # Process author string into list
            author_string = author_tag.get_text(strip=True)
            author_list = [name.strip() for name in author_string.split(",")]
            
            paper_records.append({
                "title": paper_title,
                "link": paper_url,
                "authors": author_list
            })
    
    return paper_records


def store_papers_in_database(paper_data: List[Dict], db_host: str = "mongodb://localhost:27017/"):
    """
    Insert paper records into MongoDB collection
    
    Args:
        paper_data: List of paper dictionaries to insert
        db_host: MongoDB connection string
    """
    mongo_client = pymongo.MongoClient(db_host)
    database = mongo_client["nips"]
    papers_collection = database["nips"]
    
    # Clear existing data before inserting new records
    papers_collection.delete_many({})
    
    if paper_data:
        papers_collection.insert_many(paper_data)
        print(f"✓ Successfully stored {len(paper_data)} papers in database")
    else:
        print("⚠ No papers to insert")


def main():
    """Main execution flow for scraping and storing papers"""
    CONFERENCE_URL = "https://papers.nips.cc/paper_files/paper/2024"
    BASE_DOMAIN = "https://papers.nips.cc"
    
    print("Fetching papers from NIPS 2024...")
    soup = fetch_paper_listings(CONFERENCE_URL)
    
    print("Extracting paper metadata...")
    papers = extract_paper_metadata(soup, BASE_DOMAIN)
    
    print(f"Found {len(papers)} papers")
    
    print("Storing in MongoDB...")
    store_papers_in_database(papers)
    
    print("Process complete!")


if __name__ == "__main__":
    main()

