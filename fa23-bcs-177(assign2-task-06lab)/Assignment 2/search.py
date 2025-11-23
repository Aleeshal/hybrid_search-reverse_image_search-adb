"""
Advanced Hybrid Search API for NIPS Conference Papers
Integrates lexical retrieval (BM25) with neural semantic matching
"""

from typing import List, Dict, Optional, Set
import re
import math
import numpy as np
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
import pymongo
from fastapi import FastAPI, HTTPException, Query as QueryParam
from pydantic import BaseModel, Field
import uvicorn

# Ensure NLTK resources are available
for resource in ['punkt_tab', 'stopwords']:
    try:
        nltk.download(resource, quiet=True)
    except:
        continue

# API Application Instance
api = FastAPI(
    title="NIPS Conference Paper Search Engine",
    description="Dual-mode retrieval system combining keyword and semantic search",
    version="2.0.0"
)

# System State Management
class SearchEngineState:
    """Encapsulates all search engine components and data"""
    def __init__(self):
        self.semantic_encoder: Optional[SentenceTransformer] = None
        self.document_embeddings: Optional[np.ndarray] = None
        self.lexicon: Dict[str, int] = {}
        self.term_doc_freq: List[int] = []
        self.term_freq_map: Dict[str, int] = {}
        self.doc_term_counts: List[Dict[str, int]] = []
        self.paper_ids: List[str] = []
        self.paper_records: List[Dict] = []
        self.corpus_size: int = 0
        self.avg_doc_length: float = 0.0
        self.excluded_words: Set[str] = set()

engine_state = SearchEngineState()


# Request/Response Models
class SearchQuery(BaseModel):
    """Input schema for search requests"""
    query: str = Field(..., description="Search query text")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Weight for BM25 vs semantic (0=semantic only, 1=BM25 only)")
    limit: int = Field(10, ge=1, le=100, description="Maximum results to return")


class PaperResult(BaseModel):
    """Individual paper search result"""
    id: str
    title: str
    authors: List[str]
    link: str
    bm25_score: float
    semantic_score: float
    combined_score: float


class SearchResults(BaseModel):
    """Complete search response"""
    papers: List[PaperResult]
    count: int
    query_text: str
    alpha_value: float


# Text Processing Functions
def preprocess_text(text: str) -> List[str]:
    """
    Normalize and tokenize input text
    
    Workflow:
    1. Convert to lowercase
    2. Remove non-alphanumeric characters
    3. Tokenize into words
    4. Filter stopwords
    """
    normalized = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", normalized)
    tokens = word_tokenize(cleaned)
    return [t for t in tokens if t and t not in engine_state.excluded_words]


def construct_lexicon(token_lists: List[List[str]]) -> None:
    """
    Build vocabulary and compute document frequency statistics
    
    Creates:
    - lexicon: maps terms to indices
    - term_doc_freq: count of documents containing each term
    - term_freq_map: same data as dictionary
    """
    doc_frequency = Counter()
    
    for tokens in token_lists:
        unique_terms = set(tokens)
        for term in unique_terms:
            if term not in engine_state.lexicon:
                engine_state.lexicon[term] = len(engine_state.lexicon)
            doc_frequency[term] += 1
    
    vocab_size = len(engine_state.lexicon)
    engine_state.term_doc_freq = [0] * vocab_size
    
    for term, idx in engine_state.lexicon.items():
        freq = doc_frequency[term]
        engine_state.term_doc_freq[idx] = freq
        engine_state.term_freq_map[term] = freq



def calculate_bm25_scores(query_text: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """
    Compute BM25 relevance scores for all documents
    
    Parameters:
    - k1: term frequency saturation parameter
    - b: document length normalization factor
    
    Returns:
    - Array of scores for each document
    """
    query_tokens = preprocess_text(query_text)
    
    # Calculate inverse document frequency for query terms
    idf_values = {}
    for term in query_tokens:
        doc_count = engine_state.term_freq_map.get(term, 0)
        # BM25 IDF formula with smoothing
        idf_values[term] = math.log(
            (engine_state.corpus_size - doc_count + 0.5) / (doc_count + 0.5) + 1.0
        )
    
    scores = np.zeros(engine_state.corpus_size, dtype=np.float64)
    
    for doc_idx, term_counts in enumerate(engine_state.doc_term_counts):
        doc_length = sum(term_counts.values())
        length_norm = (1 - b) + b * (doc_length / engine_state.avg_doc_length)
        
        doc_score = 0.0
        for term in query_tokens:
            term_freq = term_counts.get(term, 0)
            if term_freq > 0:
                numerator = term_freq * (k1 + 1)
                denominator = term_freq + k1 * length_norm
                doc_score += idf_values[term] * (numerator / denominator)
        
        scores[doc_idx] = doc_score
    
    return scores


def encode_query(query_text: str) -> np.ndarray:
    """Generate semantic embedding for query"""
    embedding = engine_state.semantic_encoder.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    return embedding[0]


def compute_semantic_similarity(query_vec: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between query and all documents"""
    # Matrix multiplication with normalized vectors gives cosine similarity
    return engine_state.document_embeddings @ query_vec


def scale_to_unit_range(scores: np.ndarray) -> np.ndarray:
    """
    Normalize scores to [0, 1] range using min-max scaling
    """
    min_score = scores.min()
    max_score = scores.max()
    
    # Handle edge case where all scores are identical
    if max_score - min_score < 1e-12:
        return np.zeros_like(scores)
    
    return (scores - min_score) / (max_score - min_score)



def execute_hybrid_search(query_text: str, alpha: float = 0.5, limit: int = 10) -> List[Dict]:
    """
    Perform combined BM25 and semantic search
    
    Process:
    1. Calculate BM25 keyword scores
    2. Calculate semantic similarity scores
    3. Normalize both to [0, 1]
    4. Combine using weighted average
    5. Rank and return top results
    """
    # Compute individual scores
    bm25_raw = calculate_bm25_scores(query_text)
    semantic_raw = compute_semantic_similarity(encode_query(query_text))
    
    # Normalize to common scale
    bm25_normalized = scale_to_unit_range(bm25_raw)
    semantic_normalized = scale_to_unit_range(semantic_raw)
    
    # Weighted combination
    hybrid_scores = alpha * bm25_normalized + (1 - alpha) * semantic_normalized
    
    # Build result objects
    results = []
    for idx in range(len(engine_state.paper_records)):
        results.append({
            "id": engine_state.paper_ids[idx],
            "title": engine_state.paper_records[idx]["title"],
            "authors": engine_state.paper_records[idx]["authors"],
            "link": engine_state.paper_records[idx]["link"],
            "bm25_score": float(bm25_normalized[idx]),
            "semantic_score": float(semantic_normalized[idx]),
            "combined_score": float(hybrid_scores[idx])
        })
    
    # Sort by combined score (descending) and apply limit
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:limit]


def initialize_from_mongodb():
    """
    Load papers from MongoDB and prepare search infrastructure
    
    Steps:
    1. Connect to database and retrieve papers
    2. Tokenize all documents
    3. Build vocabulary and statistics
    4. Generate semantic embeddings
    5. Prepare all search components
    """
    try:
        # Database connection
        mongo_client = pymongo.MongoClient("mongodb://localhost:27017/")
        database = mongo_client["nips"]
        papers_collection = database["nips"]
        
        # Fetch all papers
        paper_list = list(papers_collection.find({}))
        
        if not paper_list:
            raise HTTPException(
                status_code=500,
                detail="Database is empty. Run nips.py to populate papers first."
            )
        
        # Initialize stopwords
        engine_state.excluded_words = set(stopwords.words('english'))
        
        # Prepare documents for indexing
        engine_state.paper_records = []
        engine_state.paper_ids = []
        
        for idx, paper in enumerate(paper_list):
            # Combine title and authors for comprehensive search
            searchable_content = f"{paper['title']} {' '.join(paper['authors'])}"
            engine_state.paper_records.append({
                "title": paper["title"],
                "authors": paper["authors"],
                "link": paper["link"],
                "searchable_content": searchable_content
            })
            engine_state.paper_ids.append(f"P{idx:03d}")
        
        # Tokenize all documents
        tokenized_docs = [
            preprocess_text(rec["searchable_content"]) 
            for rec in engine_state.paper_records
        ]
        
        # Build search infrastructure
        construct_lexicon(tokenized_docs)
        
        engine_state.corpus_size = len(engine_state.paper_records)
        engine_state.avg_doc_length = sum(len(toks) for toks in tokenized_docs) / engine_state.corpus_size
        
        # Generate term frequency maps for each document
        engine_state.doc_term_counts = []
        for tokens in tokenized_docs:
            tf_map = {}
            for token in tokens:
                tf_map[token] = tf_map.get(token, 0) + 1
            engine_state.doc_term_counts.append(tf_map)
        
        # Initialize semantic encoder
        engine_state.semantic_encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Generate embeddings for all documents
        searchable_texts = [rec["searchable_content"] for rec in engine_state.paper_records]
        engine_state.document_embeddings = engine_state.semantic_encoder.encode(
            searchable_texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        print(f"✓ Initialized search engine with {engine_state.corpus_size} papers")
        
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Initialization failed: {str(error)}"
        )



# API Endpoints

@api.on_event("startup")
async def startup_initialization():
    """Bootstrap search engine on application start"""
    initialize_from_mongodb()


@api.get("/", tags=["Info"])
async def api_information():
    """Root endpoint - API overview"""
    return {
        "service": "NIPS Conference Paper Search Engine",
        "version": "2.0.0",
        "capabilities": ["hybrid_search", "bm25_retrieval", "semantic_search"],
        "available_endpoints": {
            "search_get": "/search",
            "search_post": "/search",
            "status": "/health",
            "paper_detail": "/papers/{paper_id}"
        }
    }


@api.get("/health", tags=["Status"])
async def system_health():
    """Check system status and loaded data"""
    return {
        "status": "operational",
        "indexed_papers": engine_state.corpus_size,
        "embedding_model": "all-MiniLM-L6-v2",
        "vocabulary_size": len(engine_state.lexicon)
    }


@api.get("/search", response_model=SearchResults, tags=["Search"])
async def search_via_get(
    query: str = QueryParam(..., description="Search query string"),
    alpha: float = QueryParam(
        0.5, 
        ge=0.0, 
        le=1.0, 
        description="Balance factor: 0=pure semantic, 1=pure BM25"
    ),
    limit: int = QueryParam(
        10, 
        ge=1, 
        le=100, 
        description="Number of results to retrieve"
    )
):
    """
    Execute search using GET request
    
    Query parameters allow tuning between keyword-based and semantic matching
    """
    try:
        results = execute_hybrid_search(query, alpha, limit)
        return SearchResults(
            papers=results,
            count=len(results),
            query_text=query,
            alpha_value=alpha
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(error)}")


@api.post("/search", response_model=SearchResults, tags=["Search"])
async def search_via_post(request: SearchQuery):
    """
    Execute search using POST request
    
    Accepts JSON body with search parameters
    """
    try:
        results = execute_hybrid_search(request.query, request.alpha, request.limit)
        return SearchResults(
            papers=results,
            count=len(results),
            query_text=request.query,
            alpha_value=request.alpha
        )
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(error)}")


@api.get("/papers/{paper_id}", tags=["Papers"])
async def retrieve_paper_details(paper_id: str):
    """
    Fetch specific paper by its identifier
    
    Returns full paper metadata including title, authors, and link
    """
    try:
        # Extract numeric index from paper ID (format: P001, P002, etc.)
        if not paper_id.startswith("P"):
            raise ValueError("Invalid paper ID format")
        
        paper_index = int(paper_id[1:])
        
        if 0 <= paper_index < len(engine_state.paper_records):
            paper = engine_state.paper_records[paper_index]
            return {
                "id": paper_id,
                "title": paper["title"],
                "authors": paper["authors"],
                "link": paper["link"]
            }
        else:
            raise HTTPException(status_code=404, detail="Paper not found")
            
    except (ValueError, IndexError):
        raise HTTPException(status_code=404, detail="Invalid paper identifier")


# Application Entry Point
if __name__ == "__main__":
    uvicorn.run(api, host="0.0.0.0", port=8000)
