import time
import json
import argparse
from sentence_transformers import CrossEncoder
from hybrid_search import (
    weighted_search_command,
    rrf_search_command,
    enhance,
    re_rank
)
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
    rrf_search_parser.add_argument("--evaluate", action="store_true", help="runs the evaluation")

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
            
            if args.evaluate:
                
                # getting the enhanced query
                enhanced_query = enhance(query=args.query, type=args.enhance, client=client)
                
                # performing rrf_search and re ranking
                final_results = re_rank(type=args.rerank_method, query=enhanced_query, k=args.k, limit=args.limit, client=client)
                
                formatted_results = [f"Title: {result[1]["movie"]["title"]} - Description: {result[1]["movie"]["description"]}" for result in final_results]
                
                system_prompt = f"""Rate how relevant each result is to this query on a 0-3 scale:

                Query: "{args.query}"

                Results:
                {chr(10).join(formatted_results)}

                Scale:
                - 3: Highly relevant
                - 2: Relevant
                - 1: Marginally relevant
                - 0: Not relevant

                Do NOT give any numbers out than 0, 1, 2, or 3.

                Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

                [2, 0, 3, 2, 0, 1], NOTHING ELSE JUS A LIST OF SCORES FOR THE LIST OF SEARCH RESULTS. NOTHING LIKE ```JSON [..]``` JUST THE LIST OF SCORE NOTHING ELSE.
                
                """
                
                response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
                
                # print(response)
                
                response = json.loads(response.text)
                
                for i, result in enumerate(final_results):
                    print(f"{result[1]["movie"]["title"]}: {response[i]}/3")
                    
            else:
                # getting the enhanced query
                enhanced_query = enhance(query=args.query, type=args.enhance, client=client)
                
                # performing rrf_search and re ranking
                re_rank(type=args.rerank_method, query=enhanced_query, k=args.k, limit=args.limit, client=client)
                    
        case _:
            print("Hybrid Search CLI")
            parser.print_help()


if __name__ == "__main__":
    main()