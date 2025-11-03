import time
import json
import argparse
from sentence_transformers import CrossEncoder
from hybrid_search import weighted_search_command, rrf_search_command
from test_gemini import client


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # normalize command
    normalize_parser = subparsers.add_parser("normalize", help="given a list of scores it performs min-max normalization")
    normalize_parser.add_argument("scores", type=float, nargs="+", help="scores to normalize")
    
    # weighted-search command
    weighted_search_parser = subparsers.add_parser("weighted-search", help="calculates the hybrid score and does hybrid search based on that")
    weighted_search_parser.add_argument("query", type=str, help="provide the query for which we have to do the search")
    weighted_search_parser.add_argument("--alpha", type=float, nargs='?', default=0.5, help="weight")
    weighted_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="no of results to show")
    
    # rrf-search command
    rrf_search_parser = subparsers.add_parser("rrf-search", help="calcalates the reciprocal rank fusion score")
    rrf_search_parser.add_argument("query", type=str, help="provide the query for which we have to do the search")
    rrf_search_parser.add_argument("--k", type=float, nargs='?', default=60, help="weight")
    rrf_search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="no of results to show")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=["individual", "batch", "cross_encoder"], help="performs reranking after hybrid search")

    args = parser.parse_args()

    match args.command:
        
        case "normalize":
            if args.scores:
                if min(args.scores) == max(args.scores):
                    result = [1.0 for _ in range(len(args.scores))]
                    for _ in result:
                        print(_)
                else:
                    result = []
                    min_score = min(args.scores)
                    max_score = max(args.scores)
                    for score in args.scores:
                        n_score = (score-min_score)/(max_score-min_score)
                        result.append(n_score)
                        print(f"* {n_score:.4f}")
                        
        case "weighted-search":
            weighted_search_command(query=args.query, alpha=args.alpha, limit=args.limit)
            
        case "rrf-search":
            if args.enhance == 'spell':
                system_prompt = f"""Fix any spelling errors in this movie search query.

                Only correct obvious typos. Don't change correctly spelled words.

                Query: "{args.query}"

                If no errors, return the original query.
                Corrected:"""
                response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
                
                enhanced_query = response.text
                
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{enhanced_query}\n")
                
                rrf_search_command(query=enhanced_query, k=args.k, limit=args.limit)
                
            elif args.enhance == "rewrite":
                system_prompt = f"""Rewrite this movie search query to be more specific and searchable.

                Original: "{args.query}"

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
                
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{enhanced_query}\n")
                
                rrf_search_command(query=enhanced_query, k=args.k, limit=args.limit)
                
            elif args.enhance == "expand":
                system_prompt = f"""Expand this movie search query with related terms.

                Add synonyms and related concepts that might appear in movie descriptions.
                Keep expansions relevant and focused.
                This will be appended to the original query.

                Examples:

                - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
                - "action movie with bear" -> "action thriller bear chase fight adventure"
                - "comedy with bear" -> "comedy funny bear humor lighthearted"

                Query: "{args.query}"
                """
                response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
                
                enhanced_query = response.text
                
                # print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{enhanced_query}\n")
                
                rrf_search_command(query=enhanced_query, k=args.k, limit=args.limit)
                
            elif args.rerank_method == "individual":
                # getting 5 times the results 
                results = rrf_search_command(query=args.query, k=args.k, limit=5*(args.limit))
                
                # initializing the final ranking
                final_ranking = []
                
                # performing reranking
                for result in results:
                    system_prompt = f"""Rate how well this movie matches the search query.

                    Query: "{args.query}"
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
                final_results = final_results[:args.limit]
                
                print(f"Reranking top {args.limit} results using individual method...")
                print(f"Reciprocal Rank Fusion Results for {args.query} (k={args.k}):")
                for i, result in enumerate(final_results):
                    print(f"{i+1}. {result["info"][1]["movie"]["title"]}\nRerank Score: {result["final_score"]}\nRRF Score: {result["info"][1]["rrf_score"]:.4f}\nBM25 Rank: {result["info"][1]["bm_rank"]}, Semantic Rank: {result["info"][1]["css_rank"]}\n{result["info"][1]["movie"]["description"][:100]}")
                
            elif args.rerank_method == "batch":
                # getting 5 times the results 
                results = rrf_search_command(query=args.query, k=args.k, limit=5*(args.limit))
                
                doc_list_str = [{"id": result[0], "movie": result[1]["movie"]["title"], "description": result[1]["movie"]["description"]} for result in results]
                
                system_prompt = f"""Rank these movies by relevance to the search query.

                Query: "{args.query}"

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
                
                final_results = final_results[:args.limit]
                
                for i, result in enumerate(final_results):
                    print(f"{i+1}. {result[1]["movie"]["title"]}\nRRF Score: {result[1]["rrf_score"]:.4f}\nBM25 Rank: {result[1]["bm_rank"]}, Semantic Rank: {result[1]["css_rank"]}\n{result[1]["movie"]["description"][:100]}")
                    
            elif args.rerank_method == "cross_encoder":
                # getting 5 times the results 
                results = rrf_search_command(query=args.query, k=args.k, limit=5*(args.limit))
                
                cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
                
                doc_list_str = [(args.query, f"{result[1]["movie"]["title"]} - {result[1]["movie"]["description"]}") for result in results]
                
                # scores is a list of numbers, one for each pair
                scores = cross_encoder.predict(doc_list_str)
                
                scores = [{"id": i, "score": score} for i, score in enumerate(scores)]
                
                scores = sorted(scores, key=lambda x : x["score"], reverse=True)
                
                scores = scores[:args.limit]
                
                print(f"Reranking top {args.limit} results using cross_encoder method...")
                print(f"Reciprocal Rank Fusion Results for {args.query} (k={args.k}):")
                for i, score in enumerate(scores):
                    print(f"{i+1}. {results[score["id"]][1]["movie"]["title"]}\nCross Encoder Score: {score["score"]}\nRRF Score: {results[score["id"]][1]["rrf_score"]:.4f}\nBM25 Rank: {results[score["id"]][1]["bm_rank"]}, Semantic Rank: {results[score["id"]][1]["css_rank"]}\n{results[score["id"]][1]["movie"]["description"][:100]}")
                
                
                
                # print(scores)
                
                        
            else:
                rrf_search_command(query=args.query, k=args.k, limit=args.limit)
                
        case _:
            print("Hybrid Search CLI")
            parser.print_help()


if __name__ == "__main__":
    main()