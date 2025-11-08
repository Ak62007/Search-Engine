import argparse
from lib.multimodal_search import verify_image_embedding, image_search_command

def main() -> None:
    parser = argparse.ArgumentParser(description="Keyword Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # verify_image_embedding command
    verify_image_embedding_parser = subparsers.add_parser("verify_image_embedding", help="Verify the embeddings of the image")
    verify_image_embedding_parser.add_argument("path", type=str, help="image path")
    
    # image_search command
    image_search_parser = subparsers.add_parser("image_search", help="does multimodel search")
    image_search_parser.add_argument("path", type=str, help="path to the image")
    
    args = parser.parse_args()
    
    match args.command:
        case "verify_image_embedding":
            verify_image_embedding(args.path)
            
        case "image_search":
            image_search_command(args.path)
            
if __name__ == "__main__":
    main()