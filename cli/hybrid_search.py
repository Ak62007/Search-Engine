import os

from lib.semantic_search import ChunkedSemanticSearch
from invertedindex import InvertedIndex
from search_utils import load_data

class HybridSearch:
    def __init__(self, documents):
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query, limit):
        self.idx.load()
        return self.idx.bm25_search(query, limit)

    def weighted_search(self, query, alpha, limit=5):
        bms_results = self._bm25_search(query=query, limit=500*limit)
        css_results = self.semantic_search.search_chunks(query=query, limit=500*limit)
        
        # getting bm_indexes and css_indexes
        bm_indexes = list(map(lambda x : x[0], bms_results))
        css_indexes = list(map(lambda x : x["id"], css_results))
        
        # extracting the scores
        bm_scores = list(map(lambda x : x[1], bms_results))
        css_scores = list(map(lambda x : x["score"], css_results))

        # normalizing the scorces using min/max normalization
        n_bm_scores = normalize(bm_scores)
        n_css_scores = normalize(css_scores)
        
        # extracting the movies for which we have both semantic and bmscore
        # common_ids = list(map(lambda x, y: x[0] if x[0] == y["id"] else None, bms_results, css_results))
        # common_ids = [id for id in common_ids if id != None]
        
        common_ids = list(set(bm_indexes) & set(css_indexes))
        
        hybrid_info = {}
        
        for id in common_ids:
            movie = self.semantic_search.document_map[id]
            bm_score = n_bm_scores[bm_indexes.index(id)]
            css_score = n_css_scores[css_indexes.index(id)]
            h_score = hybrid_score(bm25_score=bm_score, semantic_score=css_score, alpha=alpha)
            
            hybrid_info[id] = {
                    "movie": movie,
                    "bm_score": bm_score,
                    "css_score": css_score,
                    "h_score": h_score
                }
            
        hybrid_info = sorted(hybrid_info.items(), key=lambda x: x[1]["h_score"], reverse=True)
        
        return hybrid_info[:limit]

    def rrf_search(self, query, k, limit=10):
        bms_results = self._bm25_search(query=query, limit=500*limit)
        css_results = self.semantic_search.search_chunks(query=query, limit=500*limit)
        
        # getting bm_indexes and css_indexes
        bm_indexes = list(map(lambda x : x[0], bms_results))
        css_indexes = list(map(lambda x : x["id"], css_results))
        
        union_ids = list(set(bm_indexes) | set(css_indexes))
        
        hybrid_info = {}
        
        for id in union_ids:
            if (id in bm_indexes) and (id in css_indexes):
                movie = self.semantic_search.document_map[id]
                bm_rank = bm_indexes.index(id)+1
                css_rank = css_indexes.index(id)+1
                rrf_bm_score = rrf_score(bm_rank, k)
                rrf_css_score = rrf_score(css_rank, k)
                rrf_score_com = rrf_bm_score + rrf_css_score
                
                hybrid_info[id] = {
                    "movie": movie,
                    "bm_rank": bm_rank,
                    "css_rank": css_rank,
                    "rrf_score": rrf_score_com
                }
            elif (id in bm_indexes) and (id not in css_indexes):
                movie = self.semantic_search.document_map[id]
                bm_rank = bm_indexes.index(id)+1
                rrf_bm_score = rrf_score(bm_rank, k)
                
                hybrid_info[id] = {
                    "movie": movie,
                    "bm_rank": bm_rank,
                    "css_rank": None,
                    "rrf_score": rrf_bm_score
                }
                
            elif (id not in bm_indexes) and (id in css_indexes):
                movie = self.semantic_search.document_map[id]
                css_rank = css_indexes.index(id)+1
                rrf_css_score = rrf_score(css_rank, k)
                
                hybrid_info[id] = {
                    "movie": movie,
                    "bm_rank": None,
                    "css_rank": css_rank,
                    "rrf_score": rrf_css_score
                }
                
        hybrid_info = sorted(hybrid_info.items(), key=lambda x: x[1]["rrf_score"], reverse=True)
        
        return hybrid_info[:limit]
        
    
def normalize(scores):
    if scores:
            if min(scores) == max(scores):
                result = [1.0 for _ in range(len(scores))]
                # for _ in result:
                #     print(_)
                return result
            
            else:
                result = []
                min_score = min(scores)
                max_score = max(scores)
                for score in scores:
                    n_score = (score-min_score)/(max_score-min_score)
                    result.append(n_score)
                    # print(f"* {n_score:.4f}"
                return result
            
def rrf_score(rank, k=60):
    return 1 / (k + rank)

def hybrid_score(bm25_score, semantic_score, alpha=0.5):
    return alpha * bm25_score + (1 - alpha) * semantic_score

def weighted_search_command(query, alpha, limit=5):
    data = load_data()
    hs = HybridSearch(data)
    
    results = hs.weighted_search(query, alpha, limit)
    
    for i, result in enumerate(results):
        print(f"{i+1}. {result[1]["movie"]["title"]}\nBM25: {result[1]["bm_score"]:.4f}, Semantic: {result[1]["css_score"]:.4f}\n{result[1]["movie"]["description"][:100]}")
        
        
def rrf_search_command(query, k=60, limit=10):
    data = load_data()
    hs = HybridSearch(data)
    
    results = hs.rrf_search(query, k, limit)
    
    # for i, result in enumerate(results):
    #     print(f"{i+1}. {result[1]["movie"]["title"]}\nRRF Score: {result[1]["rrf_score"]:.4f}\nBM25 Rank: {result[1]["bm_rank"]}, Semantic Rank: {result[1]["css_rank"]}\n{result[1]["movie"]["description"][:100]}")
    
    return results