## Combining Keyword and Semantic Search: A Dual-Mode Retrieval Approach

In our previous explorations of search technologies, we examined traditional SQL-based queries—which offer precision but lack flexibility—and vector-based semantic search, which excels at understanding meaning but sometimes misses exact terminology matches.

Today, we'll explore **hybrid retrieval**: a sophisticated method that merges the precision of keyword matching with the intelligence of semantic understanding.

### The Motivation

Consider a practical scenario: You're developing a medical research platform. A researcher searches for "COVID-19 treatment protocols". 

- **Pure keyword search** might miss papers that use "SARS-CoV-2 therapeutic guidelines" (different terminology, same concept)
- **Pure semantic search** might return papers about "pandemic response strategies" (semantically related but too broad)

Hybrid search bridges this gap by evaluating both lexical overlap and conceptual similarity, producing results that are both accurate and comprehensive.

### Real-World Application

Picture an e-commerce platform where users search for "wireless bluetooth earphones under $50". A keyword-only system might fail if products are listed as "cordless audio devices". A semantic-only system might include expensive headphones because they're conceptually similar. Hybrid search ensures users find exactly what they need—affordable wireless earbuds—by balancing both approaches.

## Environment Preparation

Let's begin by importing the essential libraries for text processing, numerical computation, and semantic encoding.

```python
import math
import numpy as np
import pandas as pd
from typing import List, Dict

from nltk.tokenize import word_tokenize
from sentence_transformers import SentenceTransformer
import re
import nltk
nltk.download('punkt_tab')
from nltk.corpus import stopwords
```

    [nltk_data] Downloading package punkt_tab to /Users/talha/nltk_data...
    [nltk_data]   Package punkt_tab is already up-to-date!

### Sample Document Corpus

For demonstration purposes, we'll create a diverse collection of documents spanning multiple topics. This variety will help illustrate how hybrid search handles different query types.

```python
CORPUS = [
    "Affordable airline tickets from Dubai to New York City. Best prices guaranteed.",
    "Budget-friendly airfare options to NYC with flexible dates and multiple carriers.",
    "World Cup soccer tournament attracts billions of viewers globally every four years.",
    "Advanced sports analytics using expected goals metrics and player movement tracking.",
    "Introduction to machine learning: neural networks and deep learning fundamentals.",
    "Artificial intelligence in transportation: predictive algorithms for flight scheduling.",
    "Explore Istanbul: ancient history, culinary delights, and scenic Bosphorus tours.",
    "Manhattan visitor's handbook: public transit, cultural attractions, and local cuisine.",
    "NBA Eastern Conference: New York Knicks reach playoffs semifinals.",
    "Traveler's guide to airports: luggage policies, connecting flights, and lounge access."
]

IDENTIFIERS = [f"DOC{i:02d}" for i in range(len(CORPUS))]
excluded_terms = set(stopwords.words('english'))

def preprocess_text(content: str) -> List[str]:
    content = content.lower()
    content = re.sub(r"[^a-z0-9\s]", " ", content)
    tokens = word_tokenize(content)
    return [token for token in tokens if token and token not in excluded_terms]

processed_corpus = [preprocess_text(doc) for doc in CORPUS]
```



## Lexical Retrieval with BM25

BM25 (Best Match 25) represents a probabilistic ranking function that scores documents based on term frequency while accounting for document length variations. It's widely deployed in production search systems due to its effectiveness and efficiency.

**Core Intuition**: Documents containing query terms more frequently are more relevant, but this relationship isn't linear—there's a saturation point. Additionally, longer documents naturally contain more terms, so we normalize by length.

The mathematical formulation is (**optional reading for those comfortable with equations**):

$$
\text{score}(Q, D) = \sum_{t \in Q} IDF(t) \cdot \frac{TF(t, D) \cdot (k_1 + 1)}{TF(t, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avglen}}\right)}
$$

Where:
- $TF(t, D)$ = occurrences of term $t$ in document $D$
- $|D|$ = total terms in document $D$
- $\text{avglen}$ = mean document length in corpus
- $IDF(t) = \ln \frac{N - DF(t) + 0.5}{DF(t) + 0.5}$ where $DF(t)$ = documents containing term $t$
- $k_1$ and $b$ = tuning constants (typically $k_1 = 1.5$, $b = 0.75$)

> The $IDF$ component (**inverse document frequency**) reduces the weight of common terms that appear across many documents.

Here's a Python implementation:

```python
"""Implementation of BM25 ranking algorithm"""

# Build vocabulary and compute statistics
def create_vocabulary(token_lists: List[List[str]]) -> tuple:
    term_to_id = {}
    doc_frequencies = {}
    
    for tokens in token_lists:
        unique_in_doc = set()
        for term in tokens:
            if term not in term_to_id:
                term_to_id[term] = len(term_to_id)
            if term not in unique_in_doc:
                doc_frequencies[term] = doc_frequencies.get(term, 0) + 1
                unique_in_doc.add(term)
    
    df_array = [0] * len(term_to_id)
    for term, idx in term_to_id.items():
        df_array[idx] = doc_frequencies[term]
    
    return term_to_id, df_array, doc_frequencies

vocabulary, df_array, df_map = create_vocabulary(processed_corpus)
total_docs = len(CORPUS)
average_length = sum(len(tokens) for tokens in processed_corpus) / total_docs

# Pre-calculate term frequencies for each document
document_term_freqs = []
for tokens in processed_corpus:
    freq_dict = {}
    for term in tokens:
        freq_dict[term] = freq_dict.get(term, 0) + 1
    document_term_freqs.append(freq_dict)

# BM25 scoring function
def compute_bm25(query_string: str, k1=1.5, b=0.75) -> np.ndarray:
    query_terms = preprocess_text(query_string)
    
    # Calculate IDF for each query term
    idf_scores = {}
    for term in query_terms:
        df_count = df_map.get(term, 0)
        idf_scores[term] = math.log((total_docs - df_count + 0.5) / (df_count + 0.5) + 1.0)
    
    scores = np.zeros(total_docs, dtype=float)
    
    for doc_idx, term_freqs in enumerate(document_term_freqs):
        doc_length = sum(term_freqs.values())
        length_factor = (1 - b) + b * (doc_length / average_length)
        
        doc_score = 0.0
        for term in query_terms:
            tf = term_freqs.get(term, 0)
            if tf > 0:
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * length_factor
                doc_score += idf_scores[term] * (numerator / denominator)
        
        scores[doc_idx] = doc_score
    
    return scores
```


## Neural Semantic Matching

Now let's implement the complementary approach: semantic similarity using neural embeddings.

```python
encoder_model = SentenceTransformer("all-MiniLM-L6-v2")
document_vectors = encoder_model.encode(CORPUS, convert_to_numpy=True, normalize_embeddings=True)

def encode_query(query_string: str) -> np.ndarray:
    return encoder_model.encode([query_string], convert_to_numpy=True, normalize_embeddings=True)[0]

def calculate_similarity(query_vector: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    # Dot product of normalized vectors = cosine similarity
    return doc_matrix @ query_vector
```

## The Hybrid Approach

Hybrid retrieval combines BM25 lexical scores with semantic similarity scores. Since these metrics operate on different scales, we normalize both to the $[0, 1]$ range before combining them.

The combination formula:

$$
\text{final\_score}(Q, D) = \beta \cdot \text{normalized\_bm25}(Q, D) + (1 - \beta) \cdot \text{normalized\_semantic}(Q, D)
$$

> The parameter $\beta$ acts as a control dial: higher values favor keyword precision, lower values favor semantic understanding.

```python
EPSILON = 1e-12

def normalize_to_unit(scores: np.ndarray) -> np.ndarray:
    min_val, max_val = scores.min(), scores.max()
    if max_val - min_val < EPSILON:
        return np.zeros_like(scores)
    return (scores - min_val) / (max_val - min_val)

def hybrid_retrieval(query_string: str, beta: float = 0.5) -> pd.DataFrame:
    
    lexical_scores = normalize_to_unit(compute_bm25(query_string))
    semantic_scores = normalize_to_unit(calculate_similarity(encode_query(query_string), document_vectors))

    combined_scores = beta * lexical_scores + (1 - beta) * semantic_scores

    results = pd.DataFrame({
        "ID": IDENTIFIERS,
        "Document": CORPUS,
        "Lexical": lexical_scores,
        "Semantic": semantic_scores,
        f"Combined (β={beta:.2f})": combined_scores
    }).sort_values(by=f"Combined (β={beta:.2f})", ascending=False).reset_index(drop=True)
    
    return results
```

### Executing a Search Query

Let's test with $\beta = 0.3$, which emphasizes semantic matching over exact keywords.

```python
search_results = hybrid_retrieval("affordable airline tickets to New York", beta=0.3)

search_results
```

Experimenting with different $\beta$ values reveals how the balance shifts between keyword precision and semantic breadth.

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ID</th>
      <th>Document</th>
      <th>Lexical</th>
      <th>Semantic</th>
      <th>Combined (β=0.30)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DOC00</td>
      <td>Affordable airline tickets from Dubai to New York City. Best prices guaranteed.</td>
      <td>1.000000</td>
      <td>0.951896</td>
      <td>0.966327</td>
    </tr>
    <tr>
      <th>1</th>
      <td>DOC01</td>
      <td>Budget-friendly airfare options to NYC with flexible dates and multiple carriers.</td>
      <td>0.000000</td>
      <td>1.000000</td>
      <td>0.700000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>DOC07</td>
      <td>Manhattan visitor's handbook: public transit, cultural attractions, and local cuisine.</td>
      <td>0.346635</td>
      <td>0.709671</td>
      <td>0.600760</td>
    </tr>
    <tr>
      <th>3</th>
      <td>DOC05</td>
      <td>Artificial intelligence in transportation: predictive algorithms for flight scheduling.</td>
      <td>0.000000</td>
      <td>0.544978</td>
      <td>0.381485</td>
    </tr>
    <tr>
      <th>4</th>
      <td>DOC08</td>
      <td>NBA Eastern Conference: New York Knicks reach playoffs semifinals.</td>
      <td>0.385365</td>
      <td>0.363443</td>
      <td>0.370019</td>
    </tr>
    <tr>
      <th>5</th>
      <td>DOC09</td>
      <td>Traveler's guide to airports: luggage policies, connecting flights, and lounge access.</td>
      <td>0.000000</td>
      <td>0.451535</td>
      <td>0.316074</td>
    </tr>
    <tr>
      <th>6</th>
      <td>DOC06</td>
      <td>Explore Istanbul: ancient history, culinary delights, and scenic Bosphorus tours.</td>
      <td>0.000000</td>
      <td>0.295840</td>
      <td>0.207088</td>
    </tr>
    <tr>
      <th>7</th>
      <td>DOC03</td>
      <td>Advanced sports analytics using expected goals metrics and player movement tracking.</td>
      <td>0.000000</td>
      <td>0.070316</td>
      <td>0.049221</td>
    </tr>
    <tr>
      <th>8</th>
      <td>DOC02</td>
      <td>World Cup soccer tournament attracts billions of viewers globally every four years.</td>
      <td>0.000000</td>
      <td>0.059690</td>
      <td>0.041783</td>
    </tr>
    <tr>
      <th>9</th>
      <td>DOC04</td>
      <td>Introduction to machine learning: neural networks and deep learning fundamentals.</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
  </tbody>
</table>
</div>

## Summary and Insights

Information retrieval in modern applications requires nuance. By combining lexical and semantic approaches, we create systems that understand both what users say and what they mean.

This technique is ubiquitous in production systems. Major e-commerce platforms, academic databases, and enterprise search tools all employ hybrid methods to balance precision and recall. When you search Amazon for "smartphone with good camera", the system recognizes both the exact term "smartphone" and semantically understands that "photography capabilities" and "camera quality" are relevant concepts.

Our demonstration distills these principles into a working prototype, showing how a few hundred lines of code can implement the core logic behind billion-dollar search engines.

## Extension Challenges

This foundation opens numerous paths for enhancement:

- **Scale Up**: Integrate with document databases (MongoDB) to handle thousands of academic papers, PDFs, or articles
- **Data Acquisition**: Build web scrapers to automatically collect and index content
- **Feature Engineering**: Incorporate metadata like publication dates, citation counts, or geographic tags
- **Testing & Validation**: Develop unit tests and evaluation metrics (precision, recall, nDCG)
- **Algorithm Reimplementation**: Code BM25 from scratch without libraries to deepen understanding
- **Parameter Tuning**: Systematically evaluate different $\beta$ values (0.2, 0.5, 0.8) across diverse queries to find optimal settings

---

## Looking Ahead: Production-Grade Solutions

While our implementation demonstrates core concepts, production systems leverage specialized infrastructure like **ElasticSearch** or **OpenSearch**. These platforms provide:

- Optimized BM25 implementations with extensive tuning options
- Native vector storage and similarity search
- Built-in hybrid query capabilities combining multiple ranking signals
- Horizontal scalability to billions of documents

Example ElasticSearch hybrid query:

```json
{
  "query": {
    "bool": {
      "must": [
        { "match": { "content": "affordable airline tickets to New York" } }
      ],
      "should": [
        {
          "script_score": {
            "query": { "match_all": {} },
            "script": {
              "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
              "params": { "query_vector": [/* vector representation */] }
            }
          }
        }
      ]
    }
  }
}
```

This query structure performs BM25 text matching while simultaneously computing vector similarity—exactly the hybrid approach we've built, but at enterprise scale with sub-second latencies across terabytes of data.
```

This way ElasticSearch computes BM25 relevance **and** semantic similarity, and lets you weight them as you prefer. It’s essentially the production‑grade version of the lab we built.