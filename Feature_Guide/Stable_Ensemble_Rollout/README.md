<!--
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
-->
# Switch a serving ensemble to a prewarmed release

An application sends inference requests to `/v2/models/service/versions/1/infer`. This example changes which model serves those requests while preserving the URL and tensor interface. Triton loads and warms the next release privately. The rollout script checks its output, changes the single ensemble step in `service`, then checks the same input through the public endpoint.

The example uses two CPU Python models. Both accept an FP32 tensor named `X` and return `Y` with the same shape. For the input `17`, the blue release returns `117` and the green release returns `217`. Keeping a separate model name for each release lets Triton retain the old model while the new one is prepared.

## Start the blue release

Use Linux, Python 3.8 or later, and Docker with access to the Triton 26.11 Python image. Run these commands from this guide's directory. Use a fresh model repository and keep the shell open for subsequent commands.

```bash
work=$(mktemp -d)
python3 make_repository.py "$work/models"
docker run --rm -d --name triton-ensemble-rollout \
  --shm-size=256m -p 127.0.0.1:8000:8000 \
  -v "$work/models:/models:ro" \
  nvcr.io/nvidia/tritonserver:26.11-py3 \
  tritonserver --model-repository=/models --model-control-mode=explicit \
    --load-model=service --allow-grpc=false --allow-metrics=false
```

Once the versioned readiness endpoint returns HTTP 200, send the first request:

```bash
curl -fsS --retry 30 --retry-connrefused --retry-delay 1 \
  http://127.0.0.1:8000/v2/models/service/versions/1/ready
url=http://127.0.0.1:8000
infer() {
  curl -fsS "$url/v2/models/service/versions/1/infer" \
    -H 'Content-Type: application/json' \
    -d '{"inputs":[{"name":"X","datatype":"FP32","shape":[1],"data":[17]}],"outputs":[{"name":"Y"}]}'
}
infer
```

The `Y` output contains `117`.

## Promote green

```bash
python3 rollout.py --repository "$work/models" --url "$url" \
  --cases cases.json promote release_green
infer
```

The same call now returns `217`. The script runs the reference cases against green before it reloads the public ensemble. The model's own warmup belongs to the private release. The controller sends the public load request to `service`. With the private model files unchanged, the switch and retry reuse green.

The public configuration on disk changes after the public reference checks pass. Triton and the rollout process must see the same model repository. In the example the script writes the host directory and Triton sees it through a read-only bind mount. Run Triton in explicit model-control mode and serialize public config changes through the script. Retain the prior release and its reference cases until the switch is complete.

## Recover a switch

If private acceptance fails, the serving route stays on its current release. If public acceptance fails after the route has switched, the script restores the prior public route. Clients may reach the candidate during this verification interval.

If the script stops during the switch, let any outstanding model-control request finish, then recover using the same repository and reference cases:

```bash
python3 rollout.py --repository "$work/models" --url "$url" --cases cases.json recover
infer
```

Recovery reconciles an interrupted change. To deliberately switch back after a successful green release, run the same promotion command with `release_blue`. The last committed public configuration determines which release recovery restores. A later server start using `--load-model=service` also loads that selection. A cold server performs the selected model's warmup for the new process.

The numeric checks cover the inputs supplied in `cases.json`. This guide demonstrates routing and release validation on a single Triton instance. Request latency under load depends on the deployed models and traffic.

```bash
docker stop triton-ensemble-rollout
```

## Reproduce the example in one command

The smoke test starts two Triton processes in sequence inside a CPU container. It checks rejection of an incorrect reference, promotion, reuse of green on retry and the response after a cold restart. The smoke test generates a writable model repository and disables Python bytecode writes in the Triton process. Otherwise the Python backend can create a `__pycache__` directory under the model version. Triton can then reload and warm the changed dependency on the first public switch. The manual example mounts the repository read-only inside Triton.

The test checks that green loads and warms once during private preparation. The public handoff, recovery and retry must each leave those counts unchanged. A cold restart must load and warm green once in the new process.

```bash
docker run --rm --network none --shm-size=256m \
  -v "$PWD:/example:ro" -w /example \
  --entrypoint python3 nvcr.io/nvidia/tritonserver:26.11-py3 smoke_test.py
```

The load endpoint and configuration override are described in the [model repository protocol](https://github.com/triton-inference-server/server/blob/main/docs/protocol/extension_model_repository.md#load).
