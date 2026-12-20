"""One JSON request on stdin, one model-ready body on stdout."""

import argparse
import json
import sys

from .api import canonical, pack, retrieve_and_pack
from .retrieval import load_e5


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ranked", action="store_true", help="keep the supplied session ranking")
    source.add_argument("--e5", metavar="DIR", help="rank with a local E5 model and BM25")
    parser.add_argument("--max-history", type=int, help="cap serialized history tokens")
    parser.add_argument(
        "--receipt", action="store_true", help="write costs and source IDs to stderr"
    )
    args = parser.parse_args()
    try:
        request = json.load(sys.stdin, object_pairs_hook=_unique)
        if not isinstance(request, dict) or set(request) != {"question", "at", "sessions"}:
            raise ValueError("Request must contain exactly question, at and sessions")
        if args.ranked:
            body, receipt = pack(**request, max_history=args.max_history)
        else:
            encoder = load_e5(args.e5) if args.e5 else None
            body, receipt = retrieve_and_pack(
                **request, encoder=encoder, max_history=args.max_history
            )
    except (ValueError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))
    print(canonical(body))
    if args.receipt:
        print(canonical(receipt), file=sys.stderr)
    return 0
