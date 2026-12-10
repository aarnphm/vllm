# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""python -m tools.kv_cache_replay {run,compare,trace} ..."""

import argparse
import json
from pathlib import Path

from . import agentx, compare, replay, traces, weka


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m tools.kv_cache_replay",
        description="Replay a request trace through vLLM's scheduler and KV "
        "cache manager on CPU.",
    )
    sub = ap.add_subparsers(dest="command", required=True)
    replay.add_arguments(sub.add_parser("run", help="replay one vLLM tree"))
    compare.add_arguments(
        sub.add_parser("compare", help="replay several git refs and print a table")
    )
    tr = sub.add_parser("trace", help="generate or convert a trace")
    tr.add_argument(
        "name",
        choices=[*agentx.PROFILES, *weka.SAMPLES],
        help="agentx profile, or a weka-cc sample (downloads from Hugging Face)",
    )
    tr.add_argument("--trace-dir", type=Path, default=traces.default_dir())
    a = ap.parse_args(argv)
    if a.command == "run":
        replay.run(a)
    elif a.command == "compare":
        compare.run(a)
    else:
        path = traces.resolve(a.name, a.trace_dir)
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        print(path)
        print(json.dumps(meta["summary"], indent=1))


if __name__ == "__main__":
    main()
