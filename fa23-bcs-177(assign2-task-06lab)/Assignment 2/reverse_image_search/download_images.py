"""
Image Dataset Builder for Reverse Image Search
Downloads sample images from web sources for testing
"""

import os
import requests
import time


def fetch_and_save_image(image_url, destination_path):
    """
    Download an image from URL and save to disk
    
    Args:
        image_url: Source URL for the image
        destination_path: Local file path for saving
        
    Returns:
        Boolean indicating success
    """
    try:
        http_response = requests.get(image_url, timeout=10)
        if http_response.status_code == 200:
            with open(destination_path, 'wb') as file:
                file.write(http_response.content)
            print(f"✓ Saved: {destination_path}")
            return True
    except Exception as error:
        print(f"✗ Failed to download {destination_path}: {error}")
    return False


def build_image_database():
    """
    Create directory structure and download image collection
    """
    storage_dir = "reverse_image_search/images"
    
    # Create directory if it doesn't exist
    if not os.path.exists(storage_dir):
        os.makedirs(storage_dir)
        print(f"Created directory: {storage_dir}")

    # Download database images (25 samples)
    print("\nDownloading database images...")
    for idx in range(25):
        # Using seeded random images for consistency
        image_url = f"https://picsum.photos/seed/{idx + 1000}/224/224"
        file_path = os.path.join(storage_dir, f"db_image_{idx:02d}.jpg")
        
        if not os.path.exists(file_path):
            fetch_and_save_image(image_url, file_path)
            time.sleep(0.6)  # Rate limiting courtesy

    # Download query image (different from database)
    print("\nDownloading query image...")
    query_url = "https://picsum.photos/seed/5000/224/224"
    query_path = os.path.join("reverse_image_search", "query_image.jpg")
    
    if not os.path.exists(query_path):
        fetch_and_save_image(query_url, query_path)
    
    print("\n Image dataset preparation complete!")


if __name__ == "__main__":
    build_image_database()
