import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # normalize command
    normalize_parser = subparsers.add_parser("normalize", help="given a list of scores it performs min-max normalization")
    normalize_parser.add_argument("scores", type=float, nargs="+", help="scores to normalize")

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
        
        case _:
            print("Hybrid Search CLI")
            parser.print_help()


if __name__ == "__main__":
    main()