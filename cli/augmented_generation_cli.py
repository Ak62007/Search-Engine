import argparse
from hybrid_search import enhance, re_rank
from test_gemini import client
from markdown import markdown
from bs4 import BeautifulSoup


def main():
    parser = argparse.ArgumentParser(description="Retrieval Augmented Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    rag_parser = subparsers.add_parser(
        "rag", help="Perform RAG (search + generate answer)"
    )
    rag_parser.add_argument("query", type=str, help="Search query for RAG")
    
    # summarize command
    summarize_parser = subparsers.add_parser("summarize", help="summarize the search results")
    summarize_parser.add_argument("query", type=str, help="query to search for")
    summarize_parser.add_argument("--limit", type=int, default=5, nargs='?', help="no of results to pull")

    # citations comamand
    citations_parser = subparsers.add_parser("citations", help="add citations")
    citations_parser.add_argument("query", type=str, help="query to search for")
    citations_parser.add_argument("--limit", type=int, default=5, nargs='?', help="no of results to pull")
    
    # question command
    question_parser = subparsers.add_parser("question", help="ask questions")
    question_parser.add_argument("question", type=str, help="query to search for")
    question_parser.add_argument("--limit", type=int, default=5, nargs='?', help="no of results to pull")
    
    args = parser.parse_args()

    match args.command:
        case "rag":
            query = args.query
            
            # enhancing the query 
            enhanced_query = enhance(query=query, type="rewrite", client=client)
            
            # using rrf-search and re ranking the results
            results = re_rank(type="cross_encoder", query=enhanced_query, k=60, limit=5, client=client)
            
            # formatting results
            formatted_results = [f"{i+1}. Title: {result[1]["movie"]["title"]} - Description: {result[1]["movie"]["description"]}" for i, result in enumerate(results)]
            
            system_prompt = f"""Answer the question or provide information based on the provided documents. This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            Query: {query}

            Documents:
            {formatted_results}

            Provide a comprehensive answer that addresses the query:"""
            
            response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
            
            response = response.text
            
            html = markdown(response)
            
            plain_response = ''.join(BeautifulSoup(html, "html.parser").find_all(string=True))
            
            # printing search results
            print("Search Results: ")
            for result in results:
                print(f"  - {result[1]["movie"]["title"]}")
                
            print("\nRAG Response:")
            print(plain_response)
            
        case "summarize":
            query = args.query
            
            # enhancing the query 
            enhanced_query = enhance(query=query, type="rewrite", client=client)
            
            # using rrf-search and re ranking the results
            results = re_rank(type="cross_encoder", query=enhanced_query, k=60, limit=5, client=client)
            
            # formatting results
            formatted_results = [f"{i+1}. Title: {result[1]["movie"]["title"]} - Description: {result[1]["movie"]["description"]}" for i, result in enumerate(results)]
            
            system_prompt = f"""
            Provide information useful to this query by synthesizing information from multiple search results in detail.
            The goal is to provide comprehensive information so that users know what their options are.
            Your response should be information-dense and concise, with several key pieces of information about the genre, plot, etc. of each movie.
            This should be tailored to Hoopla users. Hoopla is a movie streaming service.
            Query: {query}
            Search Results:
            {formatted_results}
            Provide a comprehensive 3–4 sentence answer that combines information from multiple sources:
            """
            response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
            
            response = response.text
            
            html = markdown(response)
            
            plain_response = ''.join(BeautifulSoup(html, "html.parser").find_all(string=True))
            
            # printing search results
            print("Search Results: ")
            for result in results:
                print(f"  - {result[1]["movie"]["title"]}")
                
            print("\nLLM Summary:")
            print(plain_response)
            
        case "citations":
            query = args.query
            
            # enhancing the query 
            # enhanced_query = enhance(query=query, type="rewrite", client=client)
            
            # using rrf-search and re ranking the results
            results = re_rank(type="cross_encoder", query=query, k=60, limit=5, client=client)
            
            # formatting results
            formatted_results = [f"{i+1}. Title: {result[1]["movie"]["title"]} - Description: {result[1]["movie"]["description"]}" for i, result in enumerate(results)]
            
            system_prompt = f"""Answer the question or provide information based on the provided documents.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            If not enough information is available to give a good answer, say so but give as good of an answer as you can while citing the sources you have.

            Query: {query}

            Documents:
            {formatted_results}

            Instructions:
            - Provide a comprehensive answer that addresses the query
            - Cite sources using [1], [2], etc. format when referencing information
            - If sources disagree, mention the different viewpoints
            - If the answer isn't in the documents, say "I don't have enough information"
            - Be direct and informative

            Answer:"""
            response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
            
            response = response.text
            
            html = markdown(response)
            
            plain_response = ''.join(BeautifulSoup(html, "html.parser").find_all(string=True))
            
            # printing search results
            print("Search Results: ")
            for result in results:
                print(f"  - {result[1]["movie"]["title"]}")
                
            print("\nLLM Answer:")
            print(plain_response)
            
        case "question":
            query = args.question
            
            # enhancing the query 
            enhanced_query = enhance(query=query, type="rewrite", client=client)
            
            # using rrf-search and re ranking the results
            results = re_rank(type="cross_encoder", query=enhanced_query, k=60, limit=5, client=client)
            
            # formatting results
            formatted_results = [f"{i+1}. Title: {result[1]["movie"]["title"]} - Description: {result[1]["movie"]["description"]}" for i, result in enumerate(results)]
            
            system_prompt = f"""Answer the user's question based on the provided movies that are available on Hoopla.

            This should be tailored to Hoopla users. Hoopla is a movie streaming service.

            Question: {query}

            Documents:
            {formatted_results}

            Instructions:
            - Answer questions directly and concisely
            - Be casual and conversational
            - Don't be cringe or hype-y
            - Talk like a normal person would in a chat conversation

            Answer:"""
            
            response = client.models.generate_content(model="gemini-2.0-flash-001", contents=system_prompt)
            
            response = response.text
            
            html = markdown(response)
            
            plain_response = ''.join(BeautifulSoup(html, "html.parser").find_all(string=True))
            
            # printing search results
            print("Search Results: ")
            for result in results:
                print(f"  - {result[1]["movie"]["title"]}")
                
            print("\nAnswer:")
            print(plain_response)
             
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()