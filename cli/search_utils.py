import json

BM25_K1 = 1.5
BM25_B = 0.75
CACHE_DIR = "./cache"

def load_data():
    try:
        with open("data/movies.json") as f:
            data = json.load(f)
            data = data["movies"]
    except:
        raise FileNotFoundError("File data/movies.json not found")
    
    return data