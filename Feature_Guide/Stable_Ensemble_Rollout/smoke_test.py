# Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""Exercise a public route switch and a cold restart with a stock Triton server."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from make_repository import build_repository
from rollout import Client, route_bytes, run, verify

HERE = Path(__file__).resolve().parent
CASES = HERE / "cases.json"


@contextmanager
def server(repository, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={repository}",
                "--model-control-mode=explicit",
                "--load-model=service",
                "--http-address=127.0.0.1",
                f"--http-port={port}",
                "--allow-grpc=false",
                "--allow-metrics=false",
                "--log-verbose=1",
                "--exit-timeout-secs=5",
            ],
            # The Python backend must leave the model repository unchanged.
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        try:
            client = Client(url)
            deadline = time.monotonic() + 60
            while process.poll() is None:
                try:
                    client.request("/v2/models/service/versions/1/ready")
                    break
                except (OSError, RuntimeError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Triton startup timed out. See {log}")
                    time.sleep(0.1)
            if process.poll() is not None:
                raise RuntimeError(
                    f"Triton exited with status {process.returncode}. See {log}"
                )
            yield url, client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if process.returncode != 0:
                raise RuntimeError(
                    f"Triton exited with status {process.returncode}. See {log}"
                )


def green_activity(log):
    text = log.read_text()
    return {
        "loads": text.count("successfully loaded 'release_green'"),
        "warmups": text.count(
            "is running warmup sample 'release_green_probe' for iteration"
        ),
    }


def exercise(repository, output):
    build_repository(repository)
    original = (repository / "service/config.pbtxt").read_bytes()
    broken = json.loads(CASES.read_text())
    broken["release_green"][0]["expected"] += 1
    wrong = repository.parent / "wrong-cases.json"
    wrong.write_text(json.dumps(broken))

    def cli(url, cases, *action, reject=False):
        result = subprocess.run(
            [
                sys.executable,
                str(HERE / "rollout.py"),
                "--repository",
                str(repository),
                "--url",
                url,
                "--cases",
                str(cases),
                *action,
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if reject:
            assert result.returncode != 0 and "release_green" in result.stderr, result
            return
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
        return json.loads(result.stdout)

    first_log = output / "server.log"
    phases = {}
    with server(repository, first_log) as (url, client):
        before = client.infer("service", 17)
        assert before == 117
        cli(url, wrong, "promote", "release_green", reject=True)
        assert client.infer("service", 17) == 117
        assert (repository / "service/config.pbtxt").read_bytes() == original
        phases["private_rejection"] = green_activity(first_log)
        # Recreate a writer stopping between the acknowledged public load and config rename.
        pending = repository / "service/.pending-switch.json"
        pending.write_text(json.dumps({"from": "release_blue", "to": "release_green"}))
        client.load_public("release_green")
        assert client.infer("service", 17) == 217
        phases["first_public_handoff"] = green_activity(first_log)
        assert cli(url, CASES, "recover") == {
            "active": "release_blue",
            "recovered": True,
        }
        assert not pending.exists() and client.infer("service", 17) == 117
        assert (repository / "service/config.pbtxt").read_bytes() == original
        phases["recovery"] = green_activity(first_log)

        verified = set()

        def reject_public_green(client, model, cases):
            if model == "service" and client.live_target() == "release_green":
                assert "release_green" in verified
                cases = broken["release_green"]
            verify(client, model, cases)
            verified.add(model)

        with patch("rollout.verify", reject_public_green):
            try:
                run("promote", repository, url, CASES, "release_green")
            except ValueError as error:
                assert str(error).startswith("service: expected 218, got 217")
            else:
                raise AssertionError("The public reference mismatch was accepted")
        restored = client.infer("service", 17)
        assert client.live_target() == "release_blue" and restored == 117
        assert not pending.exists()
        assert (repository / "service/config.pbtxt").read_bytes() == original
        phases["automatic_rollback"] = green_activity(first_log)

        promoted = cli(url, CASES, "promote", "release_green")
        assert promoted["changed"] and promoted["active"] == "release_green"
        after = client.infer("service", 17)
        assert after == 217
        phases["public_handoff"] = green_activity(first_log)
        repeated = cli(url, CASES, "promote", "release_green")
        assert not repeated["changed"] and repeated["active"] == "release_green"
        assert client.infer("service", 17) == 217
        phases["retry"] = green_activity(first_log)
        assert (repository / "service/config.pbtxt").read_bytes() == route_bytes(
            "release_green"
        )

    phases["first_process_exit"] = green_activity(first_log)
    for step, counts in phases.items():
        assert counts == {"loads": 1, "warmups": 1}, (step, phases)

    restart_log = output / "restart.log"
    with server(repository, restart_log) as (url, client):
        restarted = client.infer("service", 17)
        assert restarted == 217
        assert not cli(url, CASES, "recover")["recovered"]

    restarted_counts = green_activity(restart_log)
    assert restarted_counts == {"loads": 1, "warmups": 1}, restarted_counts
    return {
        "before": before,
        "after": after,
        "after_restart": restarted,
        "rejected_private_case": True,
        "after_automatic_rollback": restored,
        "cumulative_green_activity": phases,
        "repeated_change": repeated["changed"],
        "green_loads_in_first_process": phases["first_process_exit"]["loads"],
        "green_loads_after_cold_start": restarted_counts["loads"],
        "green_warmups_in_first_process": phases["first_process_exit"]["warmups"],
        "green_warmups_after_cold_start": restarted_counts["warmups"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        help="Save server logs and the result in an empty directory",
    )
    args = parser.parse_args()
    if not shutil.which("tritonserver"):
        parser.error(
            "Run inside the Triton server container or put tritonserver on PATH"
        )
    with tempfile.TemporaryDirectory() as tmp:
        output = args.results or Path(tmp) / "results"
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.error("The result directory must be empty")
        result = exercise(Path(tmp) / "models", output)
        text = json.dumps(result, indent=2)
        (output / "smoke.json").write_text(text + "\n")
        print(text)


if __name__ == "__main__":
    main()
