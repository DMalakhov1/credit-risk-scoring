"""Execute cleaned analysis notebooks locally and save Git-ignored copies."""

import argparse
import json
from pathlib import Path

from jupyter_client import KernelManager


def execute(source: Path, destination: Path, *, cwd: Path) -> int:
    notebook = json.loads(source.read_text(encoding="utf-8"))
    manager = KernelManager(kernel_name="python3")
    manager.start_kernel(cwd=str(cwd))
    client = manager.client()
    client.start_channels()
    client.wait_for_ready(timeout=60)
    count = 0
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            count += 1
            code = "".join(cell["source"])
            message_id = client.execute(code, stop_on_error=True)
            outputs = []
            while True:
                message = client.get_iopub_msg(timeout=180)
                if message.get("parent_header", {}).get("msg_id") != message_id:
                    continue
                kind = message["msg_type"]
                payload = message["content"]
                if kind == "status" and payload["execution_state"] == "idle":
                    break
                if kind == "stream":
                    outputs.append(
                        {
                            "output_type": "stream",
                            "name": payload["name"],
                            "text": payload["text"],
                        }
                    )
                elif kind in {"display_data", "execute_result"}:
                    output = {
                        "output_type": kind,
                        "data": payload["data"],
                        "metadata": payload["metadata"],
                    }
                    if kind == "execute_result":
                        output["execution_count"] = count
                    outputs.append(output)
                elif kind == "error":
                    detail = f"{payload['ename']}: {payload['evalue']}"
                    raise RuntimeError(f"{source.name}, cell {count}: {detail}")
            cell["outputs"] = outputs
            cell["execution_count"] = count
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
        return count
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=11)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source_dir = root / "notebooks/analysis_v1_1"
    output_dir = root / "dist/analysis_v1_1/executed"
    for source in sorted(source_dir.glob("[0-9][0-9]_*.ipynb")):
        number = int(source.name[:2])
        if args.start <= number <= args.end:
            count = execute(source, output_dir / source.name, cwd=source_dir)
            print(f"{source.name}: {count} code cells executed")


if __name__ == "__main__":
    main()
