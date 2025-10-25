#!/usr/bin/env python3

from invertedindex import (
    InvertedIndex,
    tokenize,
    LengthError,
    idf_command,
    tf_command,
    tf_idf_command,
    bm25_idf_command,
    bm25_tf_command,
    bm_search_command,
)
from search_utils import BM25_K1, BM25_B
from nltk.stem import PorterStemmer
import argparse
import math

stemmer = PorterStemmer()

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # search command
    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")
    
    # build command
    build_parser = subparsers.add_parser("build", help="Build the inverted index")
    
    # tf command
    tf_parser = subparsers.add_parser("tf", help="Helps you fing frequencies of the a word in a document")
    tf_parser.add_argument("doc_id", help="document id")
    tf_parser.add_argument("term", help="pass the word to see it's frequency in a given docid")
    
    # idf command
    idf_parser = subparsers.add_parser("idf", help="Gives you IDF value.")
    idf_parser.add_argument("text", help="pass a word to get it's IDF value")
    
    # tf-idf command
    tfidf_parser = subparsers.add_parser("tfidf", help="finds tf-idf for a given document and given term")
    tfidf_parser.add_argument("doc_id", type=int, help="document id")
    tfidf_parser.add_argument("term", type=str, help="term for which you want to find the tf-idf")
    
    # bm25idf command
    bm25idf_parser = subparsers.add_parser("bm25idf", help="finds you bm25idf for a term")
    bm25idf_parser.add_argument("term", type=str, help="give the term")
    
    # bm25tf command
    bm25_tf_parser = subparsers.add_parser(
   "bm25tf", help="Get BM25 TF score for a given document ID and term"
    )
    bm25_tf_parser.add_argument("doc_id", type=int, help="Document ID")
    bm25_tf_parser.add_argument("term", type=str, help="Term to get BM25 TF score for")
    bm25_tf_parser.add_argument("k1", type=float, nargs='?', default=BM25_K1, help="Tunable BM25 K1 parameter")
    bm25_tf_parser.add_argument("b", type=float, nargs='?', default=BM25_B, help="Tunable BM25 b parameter")
    
    # bm25search command
    bm25search_parser = subparsers.add_parser("bm25search", help="Search movies using full BM25 scoring")
    bm25search_parser.add_argument("query", type=str, help="Search query")
    
    args = parser.parse_args()

    match args.command:
        case "search":
            results = []
            invertedindex = InvertedIndex()
            try:
                # tokenize the query
                query_tokens = tokenize(args.query)
                
                # load the inverted index
                invertedindex.load()

                # interating through the query token
                for token in query_tokens:
                    for docid in invertedindex.index[token]:
                        title = invertedindex.docmap[docid]["title"]
                        if title not in results:  # Avoid duplicates
                            results.append(title)
                            if len(results) >= 5:
                                break
                    if len(results) >= 5:
                        break

                for result in results:
                    print(f"- '{result}'")
            except Exception as e:
                print(e)
                exit()
                
        case "build":
            invertedindex = InvertedIndex()
            invertedindex.build()
            invertedindex.save()
            
        case "tf":
            print(tf_command(int(args.doc_id), str(args.term)))
            
        case "idf":
            idf = idf_command(args.text)
            print(f"{idf:.2f}")
            
        case "tfidf":
            tf_idf = tf_idf_command(int(args.doc_id), str(args.term))
            print(f"{tf_idf:.2f}")
                
        case "bm25idf":
            bm_25 = bm25_idf_command(term=str(args.term))
            print(f"{bm_25:.2f}")
            
        case "bm25tf":
            bm_25_tf = bm25_tf_command(doc_id=args.doc_id, term=args.term, k1=args.k1, b=args.b)
            print(f"{bm_25_tf:.2f}")
            
        case "bm25search":
            result = bm_search_command(query=args.query)
            
            for title in result.items():
                print(f"- {title[0]}\n- {title[1]:.2f}")
        
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()