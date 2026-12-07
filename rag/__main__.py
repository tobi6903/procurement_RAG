"""CLI:  python -m rag ingest  |  python -m rag ask "question"  |  python -m rag chat"""
import argparse
import sys


def show(retriever, question, verbose):
    from .generate import answer, label
    hits = retriever.search(question)
    if verbose:
        print("\nRetrieved chunks:")
        for n, (c, score) in enumerate(hits, 1):
            print(f"  [{n}] score {score:.2f}  {label(c)}")
    result = answer(question, hits)
    print("\n" + result["answer"])
    for old, new in result["corrected"]:
        print(f"(citation check: moved {old} to [{new}])")
    if result["sources"]:
        print("\nSources:")
        for n, c in result["sources"]:
            print(f"  [{n}] {label(c)}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="parse, chunk, embed and index everything in dataset/")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("-v", "--verbose", action="store_true", help="show retrieved chunks")
    chat = sub.add_parser("chat", help="ask questions interactively")
    chat.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    if args.command == "ingest":
        from .ingest import ingest
        ingest()
        return

    from .retrieve import Retriever
    retriever = Retriever()
    if args.command == "ask":
        show(retriever, args.question, args.verbose)
        return
    while True:
        try:
            question = input("\nQuestion (blank to quit): ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        show(retriever, question, args.verbose)


if __name__ == "__main__":
    main()
