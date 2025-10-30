import json

DEFAULT_SEMANTIC_CHUNK_SIZE=4
DEFAULT_CHUNK_OVERLAP=1

def load_data():
    try:
        with open("data/movies.json") as f:
            data = json.load(f)
            data = data["movies"]
    except:
        raise FileNotFoundError("File data/movies.json not found")
    
    return data