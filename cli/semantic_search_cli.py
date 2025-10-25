#!/usr/bin/env python3

import json
import argparse
from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    SemanticSearch
)

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # verify command
    verify_parser = subparsers.add_parser("verify", help="verify the model")
    
    # embed_text command
    embed_text_parser = subparsers.add_parser("embed_text", help="get the embeddings for input text")
    embed_text_parser.add_argument("text", type=str, help="provide the text to get it's embeddings")
    
    # verify_embeddings command
    verify_embeddings_parser = subparsers.add_parser("verify_embeddings", help="loads and verify the embeddings")
    
    # embedquery command
    embedquery_parser = subparsers.add_parser("embedquery", help="creates the embeddings for the passed query")
    embedquery_parser.add_argument("query", type=str, help="query to be converted into embedding vector")
    
    # search command
    search_parser = subparsers.add_parser("search", help="get the semantic search results")
    search_parser.add_argument("query", type=str, help="query for which you need the semantic search results")
    search_parser.add_argument("--limit", type=int, nargs='?', default=5, help="how many search should be shown")
    
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
                
        case "embed_text":
            embed_text(args.text)
            
        case "verify_embeddings":
            verify_embeddings()
            
        case "embedquery":
            embed_query_text(args.query)
            
        case "search":
            ss = SemanticSearch()
            try:
                with open("data/movies.json") as f:
                    data = json.load(f)
                    data = data["movies"]
            except:
                raise FileNotFoundError("File data/movies.json not found")
    
            ss.load_or_create_embeddings(documents=data)
            results = ss.search(args.query, args.limit)
            
            # printing the results
            for i, result in enumerate(results):
                print(f"{i+1}. {result[1]["title"]}: {result[0]:.4f}\n{result[1]["description"]}\n\n")
            
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()