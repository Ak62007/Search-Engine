import argparse
import json
from hybrid_search import enhance, re_rank
from test_gemini import client

def main():
    parser = argparse.ArgumentParser(description="Search Evaluation CLI")
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of results to evaluate (k for precision@k, recall@k)",
    )

    args = parser.parse_args()
    limit = args.limit

    # run evaluation logic here
    with open("data/golden_dataset.json", 'r') as f:
        questions = json.load(f)
        questions = questions["test_cases"]
        
    for question in questions:
        
        # enhancing the query
        enhanced_query = enhance(query=question["query"], type="rewrite", client=client)
        
        
        # running rrf_search
        results = re_rank(type='cross_encoder', query=enhanced_query, k=60, limit=limit, client=client)
        
                
        # getting the retreived titles
        r_titles = [result[1]["movie"]["title"] for result in results]
        
        # print(r_titles)
        
        # calculating the accurate results
        relevant_retrieved = set(r_titles) & set(question["relevant_docs"])
        len_relevant_retrived = len(relevant_retrieved)
        total_retrived = len(r_titles)
        
        precision = len_relevant_retrived/total_retrived
        recall = len_relevant_retrived/len(question["relevant_docs"])
        f1score = 2 * (precision * recall) / (precision + recall)
        
        
        print(f"k={limit}\n")
        print(f"- Query: {question["query"]}\n  - Precision@{limit}: {precision:.4f}\n  - Recall@{limit}: {recall:.4f}\n  - F1 Score: {f1score:.4f}\n  - Retrieved: {", ".join(r_titles)}\n  - Relevant: {relevant_retrieved}\n")
        
        
        
    

if __name__ == "__main__":
    main()