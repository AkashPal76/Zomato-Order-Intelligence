"""Capture actual command output, process exit codes and a bounded load test."""

import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from fastapi.testclient import TestClient

from app.main import CANCEL, ETA, app
from tests.api_checks import orders


def verify():
    evidence = []
    for args, expected in [
        (["tests.api_checks"], 0),
        (["mlops.pipeline_gates"], 0),
        (["mlops.pipeline_gates", "--fail-demo"], 1),
    ]:
        run = subprocess.run(
            [sys.executable, "-m", *args], capture_output=True, text=True
        )
        print(run.stdout, flush=True)
        assert run.returncode == expected, (run.stderr, run.stdout)
        if expected:
            assert "constant feature: items" in run.stdout
        evidence.append(
            "~~~text\npython -m "
            + " ".join(args)
            + "\n"
            + run.stdout
            + f"exit {run.returncode}\n~~~"
        )
    if not shutil.which("docker"):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        args = [
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        server = subprocess.Popen([sys.executable, *args])
        try:
            for _ in range(60):
                if server.poll() is not None:
                    raise RuntimeError("Uvicorn exited")
                try:
                    with urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=1
                    ) as response:
                        body = response.read().decode()
                        assert json.loads(body) == {"status": "ok"}
                        evidence.append(
                            "Docker CLI unavailable; image build and run not executed. Local Uvicorn fallback:\n\n~~~text\npython "
                            + " ".join(args)
                            + f"\nGET /health {response.status} {body}\n~~~"
                        )
                        break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("Health check timed out")
        finally:
            server.terminate()
            server.wait(timeout=10)
    with TestClient(app) as client:
        m = app.state.metrics
        start = m.path.stat().st_size if m.path.exists() else 0
        for i, body in enumerate(
            orders().sample(200, random_state=42).to_dict("records")
        ):
            assert client.post([ETA, CANCEL][i % 2], json=body).status_code == 200
        stats = m.snapshot()
        assert (
            stats["total_predictions"] == 200
            and not stats["total_errors"]
            and len(m.flags) == 100
        )
        with m.path.open("rb") as stream:
            stream.seek(start)
            lines = stream.read().decode().splitlines()
        assert len(lines) == 200
        for line in lines:
            assert set(json.loads(line)) == set(
                ["timestamp", "endpoint", "model_version", "prediction", "confidence", "latency_ms", "status"]
            )
    print(stats)
    evidence.extend(
        [
            "200 sequential TestClient requests (100 per prediction route), middleware latency in milliseconds. P99 exposes waits experienced by the slowest customers that an average conceals.",
            "| P50 | P95 | P99 |\n| ---: | ---: | ---: |\n| "
            + " | ".join(f"{x:.3f}" for x in stats["latency_ms"].values())
            + " |",
            f"Errors: {stats['total_errors']}; last 100 cancellation flags: {stats['flag_share_last_100']:.1%}.",
            "First 20 records:\n\n~~~jsonl\n" + "\n".join(lines[:20]) + "\n~~~",
        ]
    )
    path = Path("docs/verification_log.md")
    heading = "## Part E verification"
    prior = path.read_text(encoding="utf8").split(heading)[0].rstrip()
    path.write_text(
        "\n\n".join(
            [prior, heading, "Command: `python -m scripts.partE_verify`", *evidence]
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    verify()
