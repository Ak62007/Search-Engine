import json
import pickle
from tqdm import tqdm
from typing import Dict, Set
from collections import defaultdict
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

# load data
with open("./data/movies.json") as d:
    data = json.load(d)
    data = data["movies"]

# load stopwords
with open("./data/stopwords.txt") as s:
    stopwords = s.read().splitlines()
    stopwords = set(stopwords)


def tokenize(text: str) -> list[str]:
    # make the translator to remove punctuations
    punctuations = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
    table = str.maketrans("", "", punctuations)
        
    # removing punctuations, lowering it and tokenizing it.
    text = text.translate(table).lower().strip().split(" ")
    # print(f"removed punctuations: {text}")
    
    # removing the stop words
    text = [word for word in text if word not in stopwords]
            
    # print(f"removed stopwords: {text}")
            
    # stemming the words
    for idx, word in enumerate(text):
        text[idx] = stemmer.stem(word)
        
    # print(f"after stemming: {text}")
    
    return text
    

class InvertedIndex:
    def __init__(self):
        self.index : Dict[str, list[int]] = defaultdict(list)
        self.docmap : Dict[int, str] = {}
        
    def __add_document(self, doc_id: int, text: str) -> None:
        text = tokenize(text)
        for word in text:
            self.index[word].append(doc_id)
        
    def get_documents(self, term: str) -> list[dict]:
        term = term.lower()
        
        # the doc_ids from the index
        ids = self.index[term]
        
        # filtering out the documents with matching ids
        result = list(filter(lambda x : x["id"] in ids, data))
        
        # sorting it by ids
        result = result.sort(key=lambda x : x["id"])
        
        return result
    
    def build(self) -> None:
        # print("Building index and docmap ...")
        for movie in data:
            # building index
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id=movie["id"], text=text)
            
            # building docmap
            self.docmap[movie["id"]] = movie
            
        # print("Done🙌")
            
    def save(self) -> None:
        with open("./cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)

        with open("./cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
            
    def load(self) -> None:
        try:
            with open("./cache/index.pkl", "rb") as f:
                self.index = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError("Index file not found in ./cache/index.pkl")

        try:
            with open("./cache/docmap.pkl", "rb") as f:
                self.docmap = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError("Index file not found in ./cache/docmap.pkl")