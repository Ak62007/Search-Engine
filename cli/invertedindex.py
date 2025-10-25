import os
import json
import math
import pickle
from tqdm import tqdm
from typing import Dict, Set, Any
from search_utils import BM25_K1, BM25_B, CACHE_DIR
from collections import defaultdict, Counter
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

class LengthError(Exception):
    pass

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
    text = text.translate(table).lower().strip().split()
    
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
        self.index : Dict[str, Set[int]] = defaultdict(set)
        self.docmap : Dict[int, Dict[str, Any]] = {}
        self.term_frequencies = defaultdict(Counter)
        self.doc_lengths: Dict[int, int] = defaultdict(int)
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")
        self.index_path = os.path.join(CACHE_DIR, "index.pkl")
        self.docmap_path = os.path.join(CACHE_DIR, "docmap.pkl")
        self.term_frequencies_path = os.path.join(CACHE_DIR, "term_frequencies.pkl")
        
        
        
    def __add_document(self, doc_id: int, text: str) -> None:
        """function used to add the docs into the index and build the word frequencies.

        Args:
            doc_id (int): id of the doc
            text (str): text contents of the doc
        """
        text = tokenize(text)
        self.doc_lengths[doc_id] = len(text)
        for word in text:
            self.index[word].add(doc_id)
            self.term_frequencies[doc_id][word] += 1
        
    def get_documents(self, term: str) -> list[dict]:
        term = term.lower()
        
        # the doc_ids from the index
        ids = self.index[term]
        
        # filtering out the documents with matching ids
        result = list(filter(lambda x : x["id"] in ids, data))
        
        # sorting it by ids
        result = sorted(result, key=lambda x : x["id"])
        
        return result
    
    def get_tf(self, doc_id: int, term: str) -> int:
        term_token = tokenize(term)
        if len(term_token) != 1:
            raise LengthError("tokenized term must have length == 1") 
        return self.term_frequencies[doc_id].get(term_token[0], 0)
    
    def get_idf(self, term: str) -> float:
        
        # tokenize the text
        t_text = tokenize(term)
        if len(t_text) != 1:
            raise LengthError("tokenized term must have length == 1")
        
        no_of_docs = len(self.docmap)
        freq_of_term = len(self.index[t_text[0]])
        
        idf = math.log((no_of_docs + 1) / (freq_of_term + 1))
        
        return idf
    
    def get_bm25_idf(self, term: str) -> float:
        
        # tokenize the text
        t_text = tokenize(term)
        if len(t_text) != 1:
            raise LengthError("tokenized term must have length == 1")
        
        no_of_docs = len(self.docmap)
        freq_of_term = len(self.index[t_text[0]])
        
        bm25_idf = math.log(((no_of_docs - freq_of_term + 0.5)/(freq_of_term + 0.5)) + 1)
        return bm25_idf
    
    def get_bm25_tf(self, doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
        
        # tokenize the text
        t_text = tokenize(term)
        if len(t_text) != 1:
            raise LengthError("tokenized term must have length == 1")
        
        tf = self.get_tf(doc_id, t_text[0])
        length_norm = 1 - b + b * (self.doc_lengths[doc_id]/self.__get_avg_doc_length())
        bm25_tf = (tf * (k1 + 1))/(tf + k1 * length_norm)
        
        return bm25_tf
    
    def bm25(self, doc_id: int, term: str) -> float:
        # tokenize the text
        t_text = tokenize(term)
        if len(t_text) != 1:
            raise LengthError("tokenized term must have length == 1")
        
        u_idf = self.get_bm25_idf(t_text[0])
        u_tf = self.get_bm25_tf(doc_id, t_text[0])
        
        bm25 = u_tf * u_idf
        
        return bm25
    
    def bm25_search(self, query: str, limit: int = 5):
        
        # tokenize query
        t_query = tokenize(query)
        
        # data structure to store the scores.
        bm_scores = defaultdict(int)
        
        for doc in self.docmap.keys():
            for word in t_query:
                bm_score = self.bm25(doc_id=doc, term=word)
                bm_scores[doc] += bm_score
                
        results = sorted(bm_scores.items(), key=lambda x: x[1] , reverse=True)
        
        return results[:limit]
        
    
    def __get_avg_doc_length(self) -> float:
        if self.doc_lengths == {}:
            return 0.0
        else:
            return sum(self.doc_lengths.values())/len(self.doc_lengths)
        
            
    def build(self) -> None:
        print("Building index and docmap ...")
        for movie in data:
            # building index
            text = f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id=movie["id"], text=text)
            
            # building docmap
            self.docmap[movie["id"]] = movie
            
        print("Done🙌")
            
    def save(self) -> None:
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)

        with open(self.docmap_path, "wb") as f:
            pickle.dump(self.docmap, f)
            
        with open(self.term_frequencies_path, "wb") as f:
            pickle.dump(self.term_frequencies, f)
            
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f) 
            
    def load(self) -> None:
        try:
            with open(self.index_path, "rb") as f:
                self.index = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"Index file not found in {self.index_path}")

        try:
            with open(self.docmap_path, "rb") as f:
                self.docmap = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"file not found in {self.docmap_path}")
        
        try:
            with open(self.term_frequencies_path, "rb") as f:
                self.term_frequencies = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"file not found in {self.term_frequencies_path}")
        
        try:
            with open(self.doc_lengths_path, "rb") as f:
                self.doc_lengths = pickle.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"file not found in {self.doc_lengths_path}")
        
        
def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    return idx.get_idf(term)

def tf_command(doc_id: int, term: str) -> int:
    idx = InvertedIndex()
    idx.load()
    return idx.get_tf(doc_id, term)

def tf_idf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    
    tf = tf_command(doc_id, term)
    idf = idf_command(term)
    
    tfidf = tf * idf
    
    return tfidf
    
def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    
    bm = idx.get_bm25_idf(term)
    return bm

def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b = BM25_B) -> float:
    idx = InvertedIndex()
    idx.load()
    
    tf = idx.get_bm25_tf(doc_id, term, k1, b)
    
    return tf

def bm_search_command(query: str):
    idx = InvertedIndex()
    idx.load()
    final_result = {}
    
    results = idx.bm25_search(query=query)
    
    for doc in results:
        title = idx.docmap[doc[0]]
        final_result[title["title"]] = doc[1]
        
    return final_result
    