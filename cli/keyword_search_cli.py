#!/usr/bin/env python3

from invertedindex import InvertedIndex, tokenize
from nltk.stem import PorterStemmer
from pprint import pprint
import argparse
import pickle
import json

stemmer = PorterStemmer()

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # search command
    search_parser = subparsers.add_parser("search", help="Search movies using BM25")
    search_parser.add_argument("query", type=str, help="Search query")
    
    # build command
    build_parser = subparsers.add_parser("build", help="Build the inverted index")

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
                        if len(results) <= 5:
                            results.append(invertedindex.docmap[docid]["title"])
                        else:
                            for result in results:
                                print(f"- '{result}'")
                            exit()
            except Exception as e:
                print(e)
                exit()
            
            # # puctuations to be removed
            # punctuations = '!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~'
            # table = str.maketrans("", "", punctuations)
            
            # # load data
            # with open("./data/movies.json") as d:
            #     data = json.load(d)
            # data = data["movies"]
            
            # # load stopwords
            # with open("./data/stopwords.txt") as s:
            #     stopwords = s.read().splitlines()
            
            # # search
            # results = []
            # for movie in data:
            #     # lowered, removed punchtuations and tokenized
            #     query = args.query.translate(table).lower().strip().split(" ")
            #     title = movie['title'].translate(table).lower().strip().split(" ")
            #     for q in query:
            #         # skip stopwords
            #         if q in stopwords:
            #             continue
            #         else:
            #             # stem the query
            #             q = stemmer.stem(q)
            #         for word in title:
            #             # skip stopwords
            #             if word in stopwords:
            #                 continue
            #             else:
            #                 # stem the title word
            #                 word = stemmer.stem(word)
            #             if q in word:
            #                 results.append(movie)
            #                 break
            #         break
            # # sort results by id and limit to 5
            # results.sort(key=lambda x: x['id'])
            # results = results[:5]
            
            # # display results
            # print(f"Searching for: {args.query}")
            # for idx, result in enumerate(results):
            #     print(f"{idx+1}. {result['title']}")
                
        case "build":
            invertedindex = InvertedIndex()
            invertedindex.build()
            invertedindex.save()
            
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
    
    
