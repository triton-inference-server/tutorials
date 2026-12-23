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
"""Build a fresh model repository for the stable ensemble rollout example."""

import argparse
import shutil
from pathlib import Path

from rollout import route_bytes

MODEL = Path(__file__).with_name("model.py")


def build_repository(repository):
    # Requiring a new directory avoids replacing models in a live repository.
    repository.mkdir(parents=True, exist_ok=False)
    for name, offset in (("release_blue", 100), ("release_green", 200)):
        release = repository / name
        (release / "1").mkdir(parents=True)
        shutil.copyfile(MODEL, release / "1/model.py")
        (release / "config.pbtxt").write_text(
            f"""name: "{name}"
backend: "python"
max_batch_size: 0
input [{{ name: "X" data_type: TYPE_FP32 dims: [1] }}]
output [{{ name: "Y" data_type: TYPE_FP32 dims: [1] }}]
instance_group [{{ kind: KIND_CPU count: 1 }}]
parameters {{ key: "offset" value {{ string_value: "{offset}" }} }}
model_warmup [{{
  name: "{name}_probe"
  batch_size: 1
  inputs {{ key: "X" value {{ data_type: TYPE_FP32 dims: [1] zero_data: true }} }}
}}]
"""
        )
    public = repository / "service"
    (public / "1").mkdir(parents=True)
    (public / "config.pbtxt").write_bytes(route_bytes("release_blue"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="New model repository directory")
    build_repository(parser.parse_args().repository)
