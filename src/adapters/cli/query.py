"""Provider-independent read-only query CLI: python -m src.adapters.cli.query."""

import argparse
from dataclasses import asdict
import json

from src.core.entities.evidence import QueryContext
from src.infrastructure.query_runtime import build_query_service
from src.utils.tracing import trace_scope


def main():
    """Run the same evidence service as HTTP; no web authentication is needed locally."""
    from src.api.settings import APISettings
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True)
    parser.add_argument("--provider", choices=("local", "bedrock"), default="local")
    parser.add_argument("--mode", choices=("rag", "direct"), default="rag")
    parser.add_argument("--top-k", type=int, choices=range(1, 21), default=5)
    args = parser.parse_args()
    service = build_query_service(APISettings(provider=args.provider))
    try:
        with trace_scope() as trace_id:
            result = service.run(args.query, QueryContext("local-cli", trace_id, args.top_k, args.mode))
            print(json.dumps({**asdict(result), "trace_id": trace_id}, ensure_ascii=False, indent=2))
    finally:
        service.close()


if __name__ == "__main__":
    main()
