import os
import time
import json
from sentence_transformers import CrossEncoder
from lib.semantic_search import ChunkedSemanticSearch
from invertedindex import InvertedIndex
from search_utils import load_data
from typing import Literal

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
    
    # print("rrf_search Results: ")
    
    # for i, result in enumerate(results):
    #     print(f"\n{i+1}. {result[1]["movie"]["title"]}\nRRF Score: {result[1]["rrf_score"]:.4f}\nBM25 Rank: {result[1]["bm_rank"]}, Semantic Rank: {result[1]["css_rank"]}\n{result[1]["movie"]["description"][:100]}")
    
    return results

def enhance(query: str, type: Literal["spell", "rewrite", "expand"], client) -> str:
    
    # print(f"Original Query: {query}")
    
    if type == 'spell':
        system_prompt = f"""Fix any spelling errors in this movie search query.

        Only correct obvious typos. Don't change correctly spelled words.

        Query: "{query}"

        If no errors, return the original query.
        Corrected:"""
        response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
        
        enhanced_query = response.text
        
        # print(f"Enhanced Query: {enhanced_query}")
        
        return enhanced_query
        
    elif type == "rewrite":
        system_prompt = f"""Rewrite this movie search query to be more specific and searchable.

        Original: "{query}"

        Consider:
        - Common movie knowledge (famous actors, popular films)
        - Genre conventions (horror = scary, animation = cartoon)
        - Keep it concise (under 10 words)
        - It should be a google style search query that's very specific
        - Don't use boolean logic

        Examples:

        - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
        - "movie about bear in london with marmalade" -> "Paddington London marmalade"
        - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

        Rewritten query:"""
        
        response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
        
        enhanced_query = response.text
        
        # print(f"Enhanced Query: {enhanced_query}")
        
        return enhanced_query
        
    elif type == "expand":
        system_prompt = f"""Expand this movie search query with related terms.

        Add synonyms and related concepts that might appear in movie descriptions.
        Keep expansions relevant and focused.
        This will be appended to the original query.

        Examples:

        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
        - "action movie with bear" -> "action thriller bear chase fight adventure"
        - "comedy with bear" -> "comedy funny bear humor lighthearted"

        Query: "{query}"
        """
        response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
        
        enhanced_query = response.text
        
        # print(f"Enhanced Query: {enhanced_query}")
        
        return enhanced_query
    
    else:
        return query
    
    
def re_rank(type: Literal["individual", "batch", "cross_encoder", ""], query: str, k: int, limit: int, client):
    if type == "individual":
        # getting 5 times the results 
        results = rrf_search_command(query=query, k=k, limit=5*limit)
        
        # initializing the final ranking
        final_ranking = []
        
        # performing reranking
        for result in results:
            system_prompt = f"""Rate how well this movie matches the search query.

            Query: "{query}"
            Movie: {result[1]["movie"]["title"]} - {result[1]["movie"]["description"][:100]}

            Consider:
            - Direct relevance to query
            - User intent (what they're looking for)
            - Content appropriateness

            Rate 0-10 (10 = perfect match).
            Give me ONLY the number in your response, no other text or explanation.

            Score:"""
            
            response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
            
            new_score = float(response.text)
            
            final_ranking.append({
                "final_score": new_score,
                "info": result
            })
            # print("sleep")
            time.sleep(4)
            
        final_results = sorted(final_ranking, key=lambda x : x["final_score"], reverse=True)
        final_results = final_results[:limit]
        
        # print(f"\nReranking top {limit} results using individual method...")
        # print(f"Reciprocal Rank Fusion Results for {query} (k={k}):")
        # for i, result in enumerate(final_results):
        #     print(f"{i+1}. {result["info"][1]["movie"]["title"]}\nRerank Score: {result["final_score"]}\nRRF Score: {result["info"][1]["rrf_score"]:.4f}\nBM25 Rank: {result["info"][1]["bm_rank"]}, Semantic Rank: {result["info"][1]["css_rank"]}\n{result["info"][1]["movie"]["description"][:100]}")
            
        return [movie["info"] for movie in final_results]
        
    elif type == "batch":
        # getting 5 times the results 
        results = rrf_search_command(query=query, k=k, limit=5*(limit))
        
        doc_list_str = [{"id": result[0], "movie": result[1]["movie"]["title"], "description": result[1]["movie"]["description"]} for result in results]
        
        system_prompt = f"""Rank these movies by relevance to the search query.

        Query: "{query}"

        Movies:
        {doc_list_str}

        Return ONLY the IDs in order of relevance (best match first). Return a valid JSON list, nothing else. For example:

        [75, 12, 34, 2, 1]
        
        CRITICAL_RULE - REMEMBER IN THE RESPONSE TERE SHOULD ONLY BE LIST OF ORDERED IDS. NOTHING ELSE. NOTHING LIKE ```json [12, 345, 789]``` just [12, 345, 789]
        """
        
        response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
        
        print(response.text)    
        new_rankings = json.loads(response.text)
        
        final_results = [result for result in results if result[0] in new_rankings]
        
        final_results = final_results[:limit]
        
        # for i, result in enumerate(final_results):
        #     print(f"\n{i+1}. {result[1]["movie"]["title"]}\nRRF Score: {result[1]["rrf_score"]:.4f}\nBM25 Rank: {result[1]["bm_rank"]}, Semantic Rank: {result[1]["css_rank"]}\n{result[1]["movie"]["description"][:100]}")
            
        return final_results
            
    elif type == "cross_encoder":
        # getting 5 times the results 
        results = rrf_search_command(query=query, k=k, limit=5*(limit))
        
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
        
        doc_list_str = [(query, f"{result[1]["movie"]["title"]} - {result[1]["movie"]["description"]}") for result in results]
        
        # scores is a list of numbers, one for each pair
        scores = cross_encoder.predict(doc_list_str)
        
        scores = [{"id": i, "score": score} for i, score in enumerate(scores)]
        
        scores = sorted(scores, key=lambda x : x["score"], reverse=True)
        
        scores = scores[:limit]
        
        final_results = []
        
        # print(f"\nReranking top {limit} results using cross_encoder method...")
        # print(f"Reciprocal Rank Fusion Results for {query} (k={k}):")
        for i, score in enumerate(scores):
            final_results.append(results[score["id"]])
            # print(f"{i+1}. {results[score["id"]][1]["movie"]["title"]}\nCross Encoder Score: {score["score"]}\nRRF Score: {results[score["id"]][1]["rrf_score"]:.4f}\nBM25 Rank: {results[score["id"]][1]["bm_rank"]}, Semantic Rank: {results[score["id"]][1]["css_rank"]}\n{results[score["id"]][1]["movie"]["description"][:100]}")
            
        return final_results
    
    else:
        return rrf_search_command(query=query, k=k, limit=limit)
        