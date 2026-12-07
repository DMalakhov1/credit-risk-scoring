"""Score a new run after strict provenance preflight; no historical fallback."""

import argparse
from pathlib import Path

from credit_risk.strict_execution import score_verified_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trusted-sha256", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = score_verified_run(
        args.root, args.manifest, args.trusted_sha256, args.model_id
    )
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result)} rows: {args.output}")


if __name__ == "__main__":
    main()
