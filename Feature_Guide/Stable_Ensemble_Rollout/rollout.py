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
"""Promote a prepared release behind the version-1 service ensemble."""

import argparse
import fcntl
import json
import math
import os
import re
import stat
import tempfile
from http.client import HTTPConnection
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4


def release_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"release_[A-Za-z0-9_]+", value):
        raise ValueError(f"Invalid release name: {value!r}")
    return value


def route_bytes(target):
    """Canonical on-disk config used by the fixture and by subsequent promotions."""
    return f"""name: "service"
platform: "ensemble"
max_batch_size: 0
input [{{ name: "X" data_type: TYPE_FP32 dims: [1] }}]
output [{{ name: "Y" data_type: TYPE_FP32 dims: [1] }}]
ensemble_scheduling {{
  step [{{ model_name: "{release_name(target)}" model_version: 1
    input_map {{ key: "X" value: "X" }} output_map {{ key: "Y" value: "Y" }}
  }}]
}}
""".encode()


def route_spec(target):
    return {
        "name": "service",
        "platform": "ensemble",
        "max_batch_size": 0,
        "input": [{"name": "X", "data_type": "TYPE_FP32", "dims": [1]}],
        "output": [{"name": "Y", "data_type": "TYPE_FP32", "dims": [1]}],
        "ensemble_scheduling": {
            "step": [
                {
                    "model_name": release_name(target),
                    "model_version": 1,
                    "input_map": {"X": "X"},
                    "output_map": {"Y": "Y"},
                }
            ]
        },
    }


def read_cases(path):
    table = json.loads(Path(path).read_bytes())
    if not isinstance(table, dict) or not table:
        raise ValueError("Expected reference cases keyed by release name")
    for name, examples in table.items():
        release_name(name)
        if not isinstance(examples, list) or not examples:
            raise ValueError(f"No reference cases for {name}")
        for case in examples:
            if (
                not isinstance(case, dict)
                or set(case) != {"input", "expected"}
                or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in case.values()
                )
            ):
                raise ValueError(f"Invalid numeric reference case for {name}")
    return table


class HTTPFailure(RuntimeError):
    def __init__(self, status, path, reason):
        self.status = status
        super().__init__(f"{path}: HTTP {status}: {reason}")


class Client:
    def __init__(self, url):
        target = urlsplit(url)
        if (
            target.scheme != "http"
            or not target.hostname
            or target.path not in ("", "/")
            or target.username
            or target.password
            or target.fragment
            or target.query
        ):
            raise ValueError(
                "Expected the base HTTP URL of the explicit-mode Triton server"
            )
        self.host, self.port = target.hostname, target.port

    def request(self, path, body=None):
        connection = HTTPConnection(self.host, self.port, timeout=60)
        try:
            payload = (
                None if body is None else json.dumps(body, allow_nan=False).encode()
            )
            connection.request(
                "GET" if payload is None else "POST",
                path,
                payload,
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise HTTPFailure(
                    response.status, path, response.read(1024).decode(errors="replace")
                )
            data = response.read()
        finally:
            connection.close()
        return json.loads(data) if data else None

    def model_config(self, model):
        return self.request(f"/v2/models/{model}/versions/1/config")

    def check_ports(self, cfg, name):
        if cfg.get("name") != name or cfg.get("max_batch_size", 0) != 0:
            raise ValueError(f"Unexpected model configuration for {name}")
        for field, port in (("input", "X"), ("output", "Y")):
            tensors = cfg.get(field, [])
            if len(tensors) == 1:
                tensor = tensors[0]
                if (
                    tensor.get("name") == port
                    and tensor.get("data_type") == "TYPE_FP32"
                    and tensor.get("dims") in ([1], ["1"])
                ):
                    continue
            raise ValueError(
                f"Expected {name}.{port} to be an FP32 tensor of shape [1]"
            )

    def live_target(self):
        config = self.model_config("service")
        self.check_ports(config, "service")
        steps = config.get("ensemble_scheduling", {}).get("step", [])
        if (
            config.get("platform") != "ensemble"
            or config.get("model_warmup")
            or config.get("parameters")
            or config.get("response_cache", {}).get("enable")
            or len(steps) != 1
        ):
            raise ValueError(
                "The public ensemble differs from the managed single-step route"
            )
        step = steps[0]
        if (
            str(step.get("model_version")) != "1"
            or step.get("input_map") != {"X": "X"}
            or step.get("output_map") != {"Y": "Y"}
        ):
            raise ValueError(
                "The public route has different version or tensor mappings"
            )
        return release_name(step.get("model_name"))

    def load_public(self, target):
        self.request(
            "/v2/repository/models/service/load",
            {"parameters": {"config": json.dumps(route_spec(target))}},
        )
        self.request("/v2/models/service/versions/1/ready")
        if self.live_target() != target:
            raise RuntimeError("Triton acknowledged a different public route")

    def prepare(self, name):
        entries = [
            row
            for row in self.request("/v2/repository/index", {})
            if row.get("name") == name
        ]
        if any(row.get("state") in ("LOADING", "UNLOADING") for row in entries):
            raise RuntimeError(f"{name} is already changing state")
        if not any(
            str(row.get("version")) == "1" and row.get("state") == "READY"
            for row in entries
        ):
            self.request(f"/v2/repository/models/{name}/load", {})
        self.request(f"/v2/models/{name}/versions/1/ready")
        self.check_ports(self.model_config(name), name)

    def infer(self, model, value):
        rid = str(uuid4())
        result = self.request(
            f"/v2/models/{model}/versions/1/infer",
            {
                "id": rid,
                "inputs": [
                    {"name": "X", "datatype": "FP32", "shape": [1], "data": [value]}
                ],
                "outputs": [{"name": "Y"}],
            },
        )
        if (
            result.get("id"),
            result.get("model_name"),
            str(result.get("model_version")),
        ) != (rid, model, "1"):
            raise ValueError("Unexpected model, version or request ID")
        outputs = result.get("outputs", [])
        if len(outputs) != 1:
            raise ValueError(f"{model}: expected exactly one output")
        output = outputs[0]
        values = output.get("data", [])
        if (
            output.get("name") != "Y"
            or output.get("shape") != [1]
            or output.get("datatype") != "FP32"
            or len(values) != 1
            or type(values[0]) not in (float, int)
            or not math.isfinite(values[0])
        ):
            raise ValueError(f"{model}: unexpected inference output")
        return values[0]


def verify(client, model, cases):
    for case in cases:
        actual = client.infer(model, case["input"])
        if not math.isclose(actual, case["expected"], rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"{model}: expected {case['expected']}, got {actual} for {case['input']}"
            )


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, data, mode):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".switch-")
    try:
        with os.fdopen(fd, "wb") as out:
            os.fchmod(out.fileno(), mode)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
        sync_dir(path.parent)
    finally:
        Path(temp).unlink(missing_ok=True)


def remove_intent(pending):
    pending.unlink()
    sync_dir(pending.parent)


def recover(client, durable, cases, pending):
    if not os.path.lexists(pending):
        if client.live_target() != durable:
            raise RuntimeError(
                "Public live and durable routes differ without a pending switch"
            )
        return False
    if not stat.S_ISREG(pending.lstat().st_mode):
        raise ValueError("Unexpected switch intent file")
    record = json.loads(pending.read_bytes())
    if not isinstance(record, dict) or set(record) != {"from", "to"}:
        raise ValueError("Invalid pending switch")
    old, new = release_name(record["from"]), release_name(record["to"])
    if old == new or durable not in (old, new) or old not in cases or new not in cases:
        raise ValueError(
            "Pending switch disagrees with the saved route or reference cases"
        )
    try:
        live = client.live_target()
    except HTTPFailure as exc:
        if exc.status not in (404, 503):
            raise
        live = None
    if live is not None and live not in (old, new):
        raise RuntimeError("Public route changed outside the pending switch")
    # Before the config rename an interrupted load may still be completing.
    # Reassert the durable old target even if a read already shows it.
    if durable == old or live != durable:
        client.load_public(durable)
    verify(client, "service", cases[durable])
    remove_intent(pending)
    return True


def run(action, repository, url, cases, candidate=None):
    references = read_cases(cases)
    if action not in ("promote", "recover"):
        raise ValueError("Choose promote or recover")
    if action == "promote" and release_name(candidate) not in references:
        raise ValueError(f"No reference cases for {candidate}")
    public = Path(repository).resolve(strict=True) / "service"
    if not stat.S_ISDIR(public.lstat().st_mode):
        raise ValueError("Expected a public model directory")
    config, pending = public / "config.pbtxt", public / ".pending-switch.json"
    client = Client(url)
    fd = os.open(
        public / ".rollout.lock",
        os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
        0o600,
    )
    with os.fdopen(fd, "r+") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode):
            raise ValueError("Expected a regular lock file")
        fcntl.flock(lock, fcntl.LOCK_EX)
        mode = config.lstat().st_mode
        if not stat.S_ISREG(mode):
            raise ValueError("Expected a regular public config")
        raw = config.read_bytes()
        prior = next((key for key in references if route_bytes(key) == raw), None)
        if prior is None:
            raise ValueError(
                "The public config is not a managed route with reference cases"
            )
        recovered = recover(client, prior, references, pending)
        if action == "recover":
            return {"active": prior, "recovered": recovered}
        verify(client, "service", references[prior])
        client.prepare(candidate)
        verify(client, candidate, references[candidate])
        if prior == candidate:
            return {"active": prior, "changed": False, "recovered": recovered}

        atomic_write(
            pending, json.dumps({"from": prior, "to": candidate}).encode(), 0o600
        )
        try:
            client.load_public(candidate)
            verify(client, "service", references[candidate])
            atomic_write(config, route_bytes(candidate), stat.S_IMODE(mode))
        except Exception as error:
            try:
                if config.read_bytes() != raw:
                    atomic_write(config, raw, stat.S_IMODE(mode))
                client.load_public(prior)
                verify(client, "service", references[prior])
            except Exception as restore_error:
                raise RuntimeError(
                    f"Switch failed ({error}); recovery required: {restore_error}"
                ) from error
            remove_intent(pending)
            raise
        remove_intent(pending)
        return {"active": candidate, "changed": True, "recovered": recovered}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--cases", required=True, type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("promote").add_argument("candidate")
    actions.add_parser("recover")
    args = parser.parse_args()
    try:
        result = run(
            args.action,
            args.repository,
            args.url,
            args.cases,
            getattr(args, "candidate", None),
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
