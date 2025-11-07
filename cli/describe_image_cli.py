import argparse
import mimetypes
from test_gemini import client
from google.genai import types

def main():
    parser = argparse.ArgumentParser(description="Describe a given image CLI")
    parser.add_argument(
        "--image",
        type=str,
        help="Image Path",
    )
    
    parser.add_argument(
        "--query",
        type=str,
        help="query to search for"
    )

    args = parser.parse_args()
    path = args.image
    query = args.query
    
    mime, _ = mimetypes.guess_type(args.image)
    mime = mime or "image/jpeg"
    
    with open(path, "rb") as f:
        image_bytes = f.read()
        
    system_prompt = """
    Given the included image and text query, rewrite the text query to improve search results from a movie database. Make sure to:
    - Synthesize visual and textual information
    - Focus on movie-specific details (actors, scenes, style, etc.)
    - Return only the rewritten query, without any additional commentary
    """
    
    response = client.models.generate_content(
        model="gemini-2.0-flash-001",
        contents=[
            system_prompt,
            types.Part.from_bytes(data=image_bytes, mime_type=mime),
            query.strip(),
        ]
    )
    
    print(f"Rewritten query: {response.text.strip()}")
    if response.usage_metadata is not None:
        print(f"Total tokens:    {response.usage_metadata.total_token_count}")
    else:
        print("NO RESPONSE")
    
if __name__ == "__main__":
    main()