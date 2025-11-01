from sentence_transformers import SentenceTransformer
from collections import defaultdict
from lib.semantic_search_utils import DEFAULT_CHUNK_OVERLAP, DEFAULT_SEMANTIC_CHUNK_SIZE, load_data
import numpy as np
import json
import os
import re

class SemanticSearch:
    def __init__(self, model_name = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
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
        
class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None
        
    def build_chunk_embeddings(self, documents):
        self.documents = documents
        all_chunks : list[str] = []
        metadata : list[dict] = []
        
        print("starting to build the chuck embeddings and it's metadata")
        # Populate self.documents and self.document_map
        for doc in documents:
            # populate document_map
            self.document_map[doc["id"]] = doc
            
            if doc["description"] == "":
                continue
            else:
                chunks = semantic_chunk(doc["description"])
                
                for i, chunk in enumerate(chunks):
                    all_chunks.append(chunk)
                    metadata.append({
                        "movie_idx": doc["id"],
                        "chunk_idx": i+1,
                        "total_chunks": len(chunks)  
                    })
        
        # Now we got all the chunks across all the movies.
        # let's get the embeddings of all the chunks
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = metadata 
        
        print("completed creating all the chunk embeddings and metadata")
        # saving the data
        print("saving the chunk embeddings and metadata")
        try:
            np.save("cache/chunk_embeddings.npy", self.chunk_embeddings)
        except Exception as e:
            raise e

        try:
            with open("cache/chunk_metadata.json", "w") as f:
                json.dump({"chunks": metadata, "total_chunks": len(all_chunks)}, f, indent=2)
        except Exception as e:
            raise e
        
        print("returned the chunked_embeddings")
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        # loading the documents
        self.documents = documents
        
        # loading the document_map
        for doc in documents:
            self.document_map[doc["id"]] = doc
            
        # check if the chunk embeddings already exists
        if os.path.exists("cache/chunk_embeddings.npy") and os.path.exists("cache/chunk_metadata.json"):
            # loading the chunk_embeddings
            self.chunk_embeddings = np.load(file="cache/chunk_embeddings.npy")
            # loading the metadata
            try:
                with open("cache/chunk_metadata.json", "r") as f:
                    self.chunk_metadata = json.load(f)
            except Exception as e:
                raise e
            
            return self.chunk_embeddings
        
        else:
            # if the embeddings not saved, we will rebuild it.
            print("calling build_chunk_embeddings function..")
            return self.build_chunk_embeddings(documents)
        
    def search_chunks(self, query: str, limit: int = 10):
        final_list = []
        chunk_scores = []
        movie_map = defaultdict(float)
        query_embedding = self.generate_embedding(query)
        
        for i, chunk_embedding in enumerate(self.chunk_embeddings):
            score = cosine_similarity(chunk_embedding, query_embedding)
            metadata = self.chunk_metadata["chunks"][i]
            # creating the movie map
            if score > movie_map[metadata["movie_idx"]]:
                movie_map[metadata["movie_idx"]] = score
            
            # creating the score info
            info = {
                "chunk_idx": metadata["chunk_idx"],
                "movie_idx": metadata["movie_idx"],
                "score": score
            }
            
            chunk_scores.append(info)
        
        sorted_movie_map = sorted(list(movie_map.items()), key=lambda x: x[1], reverse=True)
        
        filtered_movie_map = sorted_movie_map[:limit]
        
        for map in filtered_movie_map:
            final_map = {
                "id": map[0],
                "title": self.document_map[map[0]]["title"],
                "document": self.document_map[map[0]]["description"][:100],
                "score": round(map[1], 2),
                "metadata": {}
            }
            final_list.append(final_map)
            
        return final_list
        
                             
# def semantic_chunking(text: str, max_chunk: int = 4, overlap: int = 1) -> list[str]:
#     sentences = re.split(r"(?<=[.!?])\s+", text.strip())
#     chunks = []

#     step = max_chunk - overlap
#     for i in range(0, len(sentences), step):
#         chunk = " ".join(sentences[i:i + max_chunk]).strip()
#         if chunk:  # skip empty chunks
#             chunks.append(chunk)
#     return chunks    
        
def semantic_chunk(
    text: str,
    max_chunk_size: int = DEFAULT_SEMANTIC_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    text = text.strip()
    if text != '':
        sentences = re.split(r"(?<=[.!?])\s+", text)
        if len(sentences) == 1:
            if not (sentences[0].endswith('.') or sentences[0].endswith('?') or sentences[0].endswith('!')):
                return sentences
            else:
                return sentences
        chunks = []
        i = 0
        n_sentences = len(sentences)
        while i < n_sentences - overlap:
            chunk_sentences = sentences[i : i + max_chunk_size]
            chunk = " ".join(chunk_sentences).strip()
            if chunk != "":
                chunks.append(chunk)
            i += max_chunk_size - overlap
        return chunks
    else:
        return []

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
        
def embed_chunks_command():
    movies = load_data()
    css = ChunkedSemanticSearch()
    
    return css.load_or_create_chunk_embeddings(movies)

def search_chunked_command(query: str, limit: int):
    movies = load_data()
    css = ChunkedSemanticSearch()
    css.load_or_create_chunk_embeddings(movies)
    results = css.search_chunks(query, limit)
    
    return results