from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os

class SemanticSearch:
    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embeddings = None
        self.documents = None
        self.document_map = {}
        
    def generate_embedding(self, text: str):
        if text == "" or text.strip() == "":
            raise ValueError("cannot generate embeddings for empty text.")
        else:
            embeddings = self.model.encode([text])
            embeddings = embeddings[0]
            return embeddings
        
    def build_embeddings(self, documents: list[dict]):
        self.documents = documents
        text_strings = []
        # set the class features
        for doc in documents:
            self.document_map[doc["id"]] = doc
            text_strings.append(f"{doc['title']}: {doc['description']}")
        
        # getting the embeddings
        self.embeddings = self.model.encode(text_strings, show_progress_bar=True)
        
        # saving the embeddings
        np.save(file="cache/movie_embeddings.npy", arr=self.embeddings)
        
        return self.embeddings
    
    def load_or_create_embeddings(self, documents: list[dict]):
        self.documents = documents
        for doc in documents:
            self.document_map[doc["id"]] = doc
            
        if os.path.exists("cache/movie_embeddings.npy"):
            self.embeddings = np.load("cache/movie_embeddings.npy")
            if self.embeddings.shape[0] == len(documents):
                return self.embeddings
        else:
            return self.build_embeddings(documents)
        
    def search(self, query: str, limit: int):
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        else:
            # creating the embeddings of query
            q_embed = self.generate_embedding(query)
            scores = []
            for i in range(self.embeddings.shape[0]):
                # getting the similarity score
                score=cosine_similarity(q_embed, self.embeddings[i,:])
                scores.append((score, self.document_map[i+1]))
                
            scores = sorted(scores, key=lambda x: x[0], reverse=True)
            return scores[:limit]
        

def verify_embeddings():
    ss = SemanticSearch()
    
    # getting the movies data
    try:
        with open("data/movies.json") as f:
            data = json.load(f)
            data = data["movies"]
    except:
        raise FileNotFoundError("File data/movies.json not found")
    
    embeddings = ss.load_or_create_embeddings(documents=data)
    
    print(f"Number of docs:   {len(data)}")
    print(f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions")
        
def verify_model():
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")
    
def embed_text(text: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")
    
def embed_query_text(query: str):
    ss = SemanticSearch()
    embedding = ss.generate_embedding(query)
    
    print(f"Query: {query}")
    print(f"First 5 dimensions: {embedding[:5]}")
    print(f"Shape: {embedding.shape}")
    
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)
        