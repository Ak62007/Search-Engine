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
            # getting the enhanced query
            enhanced_query = enhance(query=args.query, type=args.enhance, client=client)
            
            # performing rrf_search and re ranking
            re_rank(type=args.rerank_method, query=enhanced_query, k=args.k, limit=args.limit, client=client)
                    
        case _:
            print("Hybrid Search CLI")
            parser.print_help()


if __name__ == "__main__":
    main()