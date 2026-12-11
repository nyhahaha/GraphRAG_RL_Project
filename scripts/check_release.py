"""Check released code, generated inputs and small checkpoints by SHA-256."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / "REPRODUCIBILITY.json").read_text(encoding="utf-8"))
    expected = {**manifest["source_sync"], **manifest["checkpoints"]}
    expected.update(manifest.get("artifacts", {}))
    expected.update({f"data/public_synthetic/{name}": value for name, value in manifest["data"].items()})
    for relative, digest in expected.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        if actual != digest:
            raise AssertionError(f"Digest mismatch: {relative}")
    print(f"Verified {len(expected)} published code/data/checkpoint hashes.")


if __name__ == "__main__":
    main()
