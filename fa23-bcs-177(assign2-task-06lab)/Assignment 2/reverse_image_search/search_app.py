"""
Visual Similarity Search Using Vision Transformers
Finds the most similar image from a database collection
"""

import os
import torch
from transformers import ViTImageProcessor, ViTModel
from PIL import Image
import torch.nn.functional as F


def initialize_vision_model():
    """
    Load Vision Transformer model and processor
    
    Returns:
        Tuple of (processor, model)
    """
    model_identifier = 'google/vit-base-patch32-224-in21k'
    print(f"Loading vision model: {model_identifier}")
    
    try:
        processor = ViTImageProcessor.from_pretrained(model_identifier)
        model = ViTModel.from_pretrained(model_identifier)
        model.eval()
        return processor, model
    except Exception as error:
        print(f"Model loading failed: {error}")
        return None, None


def extract_image_features(image_path, processor, model):
    """
    Generate feature vector from image using ViT
    
    Args:
        image_path: Path to image file
        processor: Image preprocessor
        model: Vision transformer model
        
    Returns:
        Feature embedding tensor or None on error
    """
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Extract CLS token embedding (first token represents entire image)
        features = outputs.last_hidden_state[:, 0, :]
        return features
    except Exception as error:
        print(f"Feature extraction failed for {image_path}: {error}")
        return None


def load_database_images(database_dir, processor, model):
    """
    Load and encode all images from database directory
    
    Args:
        database_dir: Path to image collection
        processor: Image preprocessor
        model: Vision model
        
    Returns:
        Dictionary mapping filenames to feature vectors
    """
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [
        f for f in os.listdir(database_dir) 
        if f.lower().endswith(image_extensions)
    ]
    
    if not image_files:
        print("No images found in database directory.")
        return {}

    print(f"Encoding {len(image_files)} database images...")
    
    database_features = {}
    for filename in image_files:
        image_path = os.path.join(database_dir, filename)
        features = extract_image_features(image_path, processor, model)
        if features is not None:
            database_features[filename] = features
            print(f"  ✓ {filename}")
    
    return database_features


def find_most_similar(query_features, database_features):
    """
    Compute similarity scores and identify best match
    
    Args:
        query_features: Query image embedding
        database_features: Dictionary of database embeddings
        
    Returns:
        Tuple of (best_match_filename, highest_score)
    """
    best_match = None
    highest_similarity = -1.0

    print("\nCalculating similarity scores...")
    
    for filename, db_features in database_features.items():
        # Cosine similarity computation
        similarity = F.cosine_similarity(query_features, db_features)
        score = similarity.item()
        
        if score > highest_similarity:
            highest_similarity = score
            best_match = filename
    
    return best_match, highest_similarity


def execute_reverse_image_search():
    """Main execution pipeline"""
    
    # Initialize model
    processor, model = initialize_vision_model()
    if model is None:
        return

    # Load database images
    database_path = "reverse_image_search/images"
    database_features = load_database_images(database_path, processor, model)
    
    if not database_features:
        return

    # Process query image
    query_image_path = "reverse_image_search/query_image.jpg"
    
    if not os.path.exists(query_image_path):
        print(f"Query image not found: {query_image_path}")
        return

    print(f"\nProcessing query: {query_image_path}")
    query_features = extract_image_features(query_image_path, processor, model)
    
    if query_features is None:
        return

    # Find best match
    match, score = find_most_similar(query_features, database_features)

    # Display results
    print("\n" + "=" * 50)
    print("REVERSE IMAGE SEARCH RESULTS")
    print("=" * 50)
    
    if match:
        print(f"Query Image:     {os.path.basename(query_image_path)}")
        print(f"Best Match:      {match}")
        print(f"Similarity:      {score:.4f}")
        print(f"Confidence:      {score * 100:.2f}%")
    else:
        print("No matching image found.")
    
    print("=" * 50)


if __name__ == "__main__":
    execute_reverse_image_search()
