from PIL import Image
import numpy as np
from sentence_transformers import SentenceTransformer
from lib.semantic_search_utils import load_data


class MultimodelSearch:
    def __init__(self, documents, model_name="clip-ViT-B-32"):
        self.model = SentenceTransformer(model_name)
        self.documents = documents
        self.texts = [f"{doc['title']}: {doc['description']}" for doc in documents]
        self.text_embeddings = self.model.encode(self.texts, show_progress_bar=True)
        
    def embed_image(self, path):
        image = Image.open(path)
        
        # getting the embeddings
        i_embeddings = self.model.encode([image])
        
        return i_embeddings[0]
    
    def search_with_image(self, path):
        
        # get image embeddings
        image_embedding = self.embed_image(path)
        
        scores = []
        
        for i, text_embedding in enumerate(self.text_embeddings):
            scores.append({"score": cosine_similarity(image_embedding, text_embedding), "idx": i, "title": self.documents[i]["title"], "description": self.documents[i]["description"]})
            
        scores = sorted(scores, key=lambda x : x["score"], reverse=True)
        
        top_results = scores[:5]
        
        return top_results
    
    
def verify_image_embedding(path):
    ms = MultimodelSearch()
    
    embedding = ms.embed_image(path)
    
    print(f"Embedding shape: {embedding.shape[0]} dimensions")
    
    return embedding

def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)

def image_search_command(path):
    data = load_data()
    
    ms = MultimodelSearch(documents=data)
    
    results = ms.search_with_image(path)
    
    for i, result in enumerate(results):
        print(f"{i+1}. {result["title"]} (similarity: {result["score"]:.3f})\n   {result["description"]:100}")
    
    return results
