#!/usr/bin/env python3

import re
import json
import argparse
from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    embed_chunks_command,
    search_chunked_command,
    semantic_chunk,
    SemanticSearch,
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
    
    # chunk command
    chunk_parser = subparsers.add_parser("chunk", help="takes a sentence and returns chunks")
    chunk_parser.add_argument("sentence", type=str, help="sentence to chunk")
    chunk_parser.add_argument("--chunk-size", type=int, nargs='?', default=200, help="size of one chunk")
    chunk_parser.add_argument("--overlap", type=int, nargs='?', help="overlap size")
    
    # semantic_chunk command
    semantic_chunk_parser = subparsers.add_parser("semantic_chunk", help="takes docs and does semantic chunking")
    semantic_chunk_parser.add_argument("text", type=str, help="text to chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs='?', default=4, help="chunking size")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs='?', default=0, help="overlap size")
    
    # embed_chunks command
    embed_chunks_parser = subparsers.add_parser("embed_chunks", help="does semantic chunking and and creates there embeddings")
    
    # search_chunked command
    search_chunked_parser = subparsers.add_parser("search_chunked", help="search the revelant results for a query using semantic chunked results")
    search_chunked_parser.add_argument("query", type=str, help="query to search for")
    search_chunked_parser.add_argument("--limit", type=int, nargs='?', default=5, help="no of results you want")
    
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
                print(f"{i+1}. {result[1]['title']}: {result[0]:.4f}\n{result[1]['description']}\n\n")
                
        case "chunk":
            print(f"Chunking {len(args.sentence)} characters")
            words = args.sentence.split()
            i = args.chunk_size
            j = 0
            count = 1
            print()
            # check = True
            while True:
                chunk=""
                for word in words[j:i]:
                    chunk += f"{word} "
                    # print(chunk)
                chunk = chunk.strip()
                print(f"{count}. {chunk}")
                
                if i >= len(words):
                    break
                
                j += (args.chunk_size - args.overlap)
                i += (args.chunk_size - args.overlap)
                count += 1
                
        case "semantic_chunk":
            print(f"Semantically chunking {len(args.text)} characters")
            
            chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
            for i, chunk in enumerate(chunks):
                print(f"{i+1}. {chunk}")
            
            
            # sentences = re.split(r"(?<=[.!?])\s+", args.text)
            # i = args.max_chunk_size
            # j = 0
            # count = 1
            # print()
            # # check = True
            # while True:
            #     chunk=""
            #     for sentence in sentences[j:i]:
            #         chunk += f"{sentence} "
            #         # print(chunk)
            #     chunk = chunk.strip()
            #     print(f"{count}. {chunk}")
                
            #     if i >= len(sentences):
            #         break
                
            #     j += (args.max_chunk_size - args.overlap)
            #     i += (args.max_chunk_size - args.overlap)
            #     count += 1
                
        case "embed_chunks":
            embeddings = embed_chunks_command()
            
            # printing the results
            print(f"Generated {len(embeddings)} chunked embeddings")
            
        case "search_chunked":
            results = search_chunked_command(args.query, args.limit)
            
            for i, result in enumerate(results):
                print(f"\n{i}. {result["title"]} (score: {result["score"]:.4f})")
                print(f"   {result["document"]}...")
            
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()