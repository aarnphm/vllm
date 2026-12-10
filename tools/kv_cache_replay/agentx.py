# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Synthetic agentic traffic: seeded and deterministic, so a profile name names
one exact trace.

The model of the fleet (every number is a profile parameter, kept in the meta):

- Agent types share one harness core segment and each adds its own tool-schema
  segment (system prompt and tools are 10k to 40k tokens). Every session adds a
  project segment and a first user message.
- The prompt of turn k+1 is the prompt of turn k, a segment for turn k's output
  (all of it, or only the visible part of a stripped reasoning burst) and a new
  tool result or user segment.
- Compaction: past a per-session threshold, the session sends a compaction
  request (the prompt and an instruction, out = summary) and continues from the
  system and project segments, the summary and its most recent turns. The
  prefix breaks after the project segment.
- Sub-agent forks: a turn spawns 2 to 16 children. A prefix fork starts from
  the parent's whole prompt and output plus a task; a fresh fork starts from the
  harness core, an explore tool schema, the parent's project segment and a task.
  The parent resumes after its last child ends, with one result per child.
- Arrival times use a nominal service model (prefill_tps, decode_tps) plus think
  and tool gaps, so a request arrives after its predecessor in the session would
  have finished.
- Edge cases: identical-prompt retries, rewinds, sessions that end at the
  context window instead of compacting, and short chat sessions.
"""

import math
import random
from pathlib import Path

from . import traces

VERSION = "agentx_gen/1"

BASE = {
    "seed": 7100,
    "n_agent_sessions": 70,
    "session_window_s": 3600.0,
    "core_tok": [3000, 6000],
    "agent_types": [  # name, weight, tool-schema tokens range
        {"name": "coder", "weight": 0.45, "tools_tok": [14000, 22000]},
        {"name": "research", "weight": 0.2, "tools_tok": [24000, 34000]},
        {"name": "review", "weight": 0.15, "tools_tok": [6000, 10000]},
        {"name": "ops", "weight": 0.2, "tools_tok": [10000, 16000]},
    ],
    "explore_tools_tok": [
        6000,
        9000,
    ],  # fresh sub-agent type (not chosen for root sessions)
    "proj_tok": {"median": 2500, "sigma": 0.7, "lo": 300, "hi": 12000},
    "first_user_tok": {"median": 300, "sigma": 1.0, "lo": 20, "hi": 6000},
    "turns": [[0.85, "lognormal", 25, 1.0, 5, 400], [0.15, "pareto", 1.2, 60, 400]],
    "tool_tok": [
        [0.86, "lognormal", 700, 0.8, 200, 3000],
        [0.11, "lognormal", 6000, 0.7, 3000, 30000],
        [0.03, "uniform", 30000, 120000],
    ],
    "p_user_interject": 0.08,
    "user_tok": {"median": 120, "sigma": 1.0, "lo": 5, "hi": 4000},
    "out_tok": {"median": 250, "sigma": 1.0, "lo": 50, "hi": 4000},
    "p_burst": 0.015,
    "burst_tok": [16000, 32000],
    "strip_think_frac": 0.5,
    "visible_tok": [100, 1500],
    "windows": [[0.35, 131072], [0.3, 200000], [0.15, 262144], [0.2, 1048576]],
    "compact_at": [0.8, 0.92],
    "p_no_compact": 0.08,
    "compact_instr_tok": 450,
    "summary_tok": [2000, 8000],
    "keep_recent_tok": [0, 30000],
    "p_fork": 0.03,
    "fork_width": [[0.5, 2, 4], [0.35, 5, 8], [0.15, 9, 16]],
    "prefix_fork_frac": 0.5,
    "child_turns": [[1.0, "lognormal", 8, 0.8, 2, 60]],
    "child_result_tok": [500, 4000],
    "child_task_tok": [100, 2500],
    "max_depth": 1,
    "p_fork_child": 0.0,
    "gaps_s": [
        [0.7, "lognormal", 2.0, 0.8, 0.2, 10],
        [0.25, "lognormal", 20, 0.7, 5, 120],
        [0.05, "uniform", 60, 1200],
    ],
    "prefill_tps": 20000.0,
    "decode_tps": 50.0,
    "p_retry": 0.01,
    "retry_delay_s": [0.5, 5.0],
    "p_rewind": 0.005,
    "chat": {
        "n_sessions": 600,
        "sys_prompts": 3,
        "sys_tok": [300, 2500],
        "turns": [[1.0, "lognormal", 2, 0.8, 1, 12]],
        "user_tok": {"median": 150, "sigma": 1.0, "lo": 5, "hi": 3000},
        "out_tok": {"median": 300, "sigma": 0.9, "lo": 10, "hi": 2000},
        "gaps_s": [[1.0, "uniform", 10, 180]],
    },
    "adversarial": None,
}


def derive(**kw):
    p = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k] = {**p[k], **v}
        else:
            p[k] = v
    return p


PROFILES = {
    # realistic mix: most sessions 10-60 turns, a Pareto tail to 400, 128k-1M windows,
    # rare forks
    "agentx-base": derive(n_agent_sessions=18, chat={"n_sessions": 350}),
    # long tail: almost every session 200-400 turns on a 1M window, heavier dumps,
    # compaction only near 1M
    "agentx-longtail": derive(
        seed=7101,
        n_agent_sessions=22,
        session_window_s=1800.0,
        turns=[[0.75, "uniform", 200, 400], [0.25, "lognormal", 60, 0.8, 20, 200]],
        tool_tok=[
            [0.8, "lognormal", 900, 0.8, 200, 3000],
            [0.14, "lognormal", 8000, 0.7, 3000, 30000],
            [0.06, "uniform", 30000, 120000],
        ],
        windows=[[0.8, 1048576], [0.2, 524288]],
        compact_at=[0.9, 0.97],
        p_no_compact=0.15,
        p_burst=0.02,
        p_fork=0.01,
        chat={"n_sessions": 300},
    ),
    # wide forks: frequent 2-16 child fan-outs, mostly from the parent's prefix, nested
    # one level
    "agentx-fanout": derive(
        seed=7102,
        n_agent_sessions=30,
        session_window_s=1800.0,
        turns=[[1.0, "lognormal", 30, 0.7, 8, 200]],
        p_fork=0.12,
        fork_width=[[0.2, 2, 4], [0.4, 5, 8], [0.4, 9, 16]],
        prefix_fork_frac=0.75,
        child_turns=[[1.0, "lognormal", 5, 0.7, 1, 30]],
        max_depth=2,
        p_fork_child=0.04,
        chat={"n_sessions": 200},
    ),
    # frequent compaction: small windows, low thresholds, varied keep-recent, so the
    # prefix breaks often
    "agentx-compaction": derive(
        seed=7103,
        n_agent_sessions=45,
        session_window_s=2400.0,
        turns=[[1.0, "lognormal", 80, 0.6, 20, 300]],
        windows=[[0.4, 65536], [0.4, 131072], [0.2, 200000]],
        compact_at=[0.45, 0.7],
        p_no_compact=0.0,
        keep_recent_tok=[0, 20000],
        summary_tok=[1000, 6000],
        tool_tok=[
            [0.85, "lognormal", 900, 0.8, 200, 3000],
            [0.12, "lognormal", 6000, 0.7, 3000, 30000],
            [0.03, "uniform", 30000, 60000],
        ],
        chat={"n_sessions": 300},
    ),
    # worst case for slabs: every prompt length n*T+1 (or prompt+out = n*T+1), many
    # concurrent sessions,
    # tiny requests interleaved with 256k-1M ones
    "agentx-adversarial": derive(
        seed=7104,
        n_agent_sessions=0,
        chat={"n_sessions": 0},
        adversarial={
            "T": [1088, 1472, 2048, 4096, 8128],
            "n_sessions": 500,
            "window_s": 300.0,
            "turns": [2, 10],
            "extra_slabs_geom_p": 0.5,
            "sys_tok": [1000, 9000],
            "n_sys": 4,
            "decode_cross_frac": 0.2,
            "out_small": [1, 32],
            "gap_s": [0.5, 20],
            "n_tiny": 3000,
            "tiny_tok": [1, 64],
            "tiny_out": [1, 16],
            "n_long": 40,
            "long_tok": [262144, 1048576],
            "long_out": [1, 256],
            "max_ctx": 1048576,
        },
    ),
}


class Gen:
    def __init__(self, p):
        self.p = p
        self.r = random.Random(p["seed"])
        self.seglen = {}
        self.next_seg = 0
        self.next_sid = 0
        self.reqs = []
        self.c = {
            k: 0
            for k in (
                "compactions",
                "sessions_ended_at_window",
                "forks",
                "fork_children",
                "prefix_forks",
                "fresh_forks",
                "nested_forks",
                "retries",
                "rewinds",
                "bursts",
                "stripped_bursts",
                "dumps_ge_30k",
                "truncated_tool_results",
                "agent_requests",
                "chat_requests",
                "compaction_requests",
                "max_prompt",
                "sessions_over_200_turns",
                "sessions_over_512k",
            )
        }

    # ---------- sampling
    def seg(self, n):
        n = max(1, int(n))
        i = self.next_seg
        self.next_seg += 1
        self.seglen[i] = n
        return i

    def sid(self):
        s = self.next_sid
        self.next_sid += 1
        return s

    def logn(self, d):
        x = d["median"] * math.exp(self.r.gauss(0.0, d["sigma"]))
        return int(min(d["hi"], max(d["lo"], x)))

    def uni(self, lo_hi):
        return self.r.randint(int(lo_hi[0]), int(lo_hi[1]))

    def mix(self, spec):
        u = self.r.random()
        acc = 0.0
        for comp in spec:
            acc += comp[0]
            if u <= acc or comp is spec[-1]:
                kind = comp[1]
                if kind == "lognormal":
                    _, _, med, sig, lo, hi = comp
                    return min(hi, max(lo, med * math.exp(self.r.gauss(0.0, sig))))
                if kind == "pareto":
                    _, _, alpha, lo, hi = comp
                    return min(hi, lo * self.r.paretovariate(alpha))
                if kind == "uniform":
                    _, _, lo, hi = comp
                    return self.r.uniform(lo, hi)
                if isinstance(kind, (int, float)):  # [w, lo, hi] integer range
                    return self.r.randint(comp[1], comp[2])
                raise ValueError(kind)

    def wchoice(self, pairs):
        u = self.r.random()
        acc = 0.0
        for w, v in pairs:
            acc += w
            if u <= acc:
                return v
        return pairs[-1][1]

    def plen(self, segs):
        return sum(self.seglen[s] for s in segs)

    def service(self, new_tok, out):
        return new_tok / self.p["prefill_tps"] + out / self.p["decode_tps"]

    def emit(self, t, sid, turn, segs, out, chat=False, window=None):
        L = self.plen(segs)
        if window is not None and L + out > window:
            raise AssertionError(f"prompt {L} + out {out} > window {window}")
        self.reqs.append(
            {
                "t": t,
                "sid": sid,
                "turn": turn,
                "segs": [[s, self.seglen[s]] for s in segs],
                "out": int(out),
            }
        )
        self.c["max_prompt"] = max(self.c["max_prompt"], L)
        self.c["chat_requests" if chat else "agent_requests"] += 1
        return L

    # ---------- fleet
    def setup(self):
        p = self.p
        # space kept free under the window so a compaction request (instruction +
        # summary) still fits
        self.margin = p["compact_instr_tok"] + p["summary_tok"][0] + 64
        self.core = self.seg(self.uni(p["core_tok"]))
        self.types = []
        for a in p["agent_types"]:
            tools = self.seg(self.uni(a["tools_tok"]))
            instr = self.seg(p["compact_instr_tok"])
            self.types.append(
                {
                    "name": a["name"],
                    "weight": a["weight"],
                    "tools": tools,
                    "instr": instr,
                }
            )
        self.explore = {
            "name": "explore",
            "tools": self.seg(self.uni(p["explore_tools_tok"])),
            "instr": self.seg(p["compact_instr_tok"]),
        }

    def run_agent(
        self, t, sid, base, prompt, atype, depth, nturns, window, threshold, no_compact
    ):
        """Run one agent stream from time t. base = segments kept on compaction; prompt
        = first prompt.
        Returns the time its last request finishes."""
        p = self.p
        turn = 0
        # prompt indices where each turn's appended part begins (for keep-recent and
        # rewind)
        bounds = []
        end_t = t
        cached = 0  # tokens assumed already computed (previous prompt + output)
        for k in range(nturns):
            L = self.plen(prompt)
            if threshold < L:
                if no_compact or self.plen(base) + p["summary_tok"][1] >= threshold:
                    # no compaction, or the kept prefix alone (e.g. a prefix fork's
                    # parent prompt) is past the threshold
                    self.c["sessions_ended_at_window"] += 1
                    break
                turn += 1
                summ = self.uni(p["summary_tok"])
                summ = max(1, min(summ, window - L - self.seglen[atype["instr"]] - 1))
                self.emit(t, sid, turn, prompt + [atype["instr"]], summ, window=window)
                self.c["compactions"] += 1
                self.c["compaction_requests"] += 1
                t += self.service(
                    self.seglen[atype["instr"]] + max(0, L - cached), summ
                ) + self.r.uniform(0.1, 1.0)
                keep = self.uni(p["keep_recent_tok"])
                recent = []
                for b in reversed(bounds):
                    if self.plen(prompt[b:]) <= keep and b >= len(base):
                        recent = prompt[b:]
                    else:
                        break
                prompt = base + [self.seg(summ)] + recent
                bounds = []
                cached = 0
                if self.plen(prompt) > threshold:  # recent too large: drop it
                    prompt = base + [prompt[len(base)]]
            L = self.plen(prompt)
            room = window - L
            out = self.logn(p["out_tok"])
            burst = self.r.random() < p["p_burst"]
            if burst:
                out = self.uni(p["burst_tok"])
                self.c["bursts"] += 1
            out = max(1, min(out, room - self.margin))
            turn += 1
            self.emit(t, sid, turn, prompt, out, window=window)
            new_tok = max(0, L - cached)
            end_t = t + self.service(new_tok, out)
            if self.r.random() < p["p_retry"]:
                # the first attempt is abandoned; the same prompt is sent again
                self.c["retries"] += 1
                t2 = t + self.r.uniform(*p["retry_delay_s"])
                turn += 1
                self.emit(t2, sid, turn, prompt, out)
                end_t = t2 + self.service(0, out)
            if k == nturns - 1:
                break
            if burst and self.r.random() < p["strip_think_frac"]:
                out_seg = self.seg(min(out, self.uni(p["visible_tok"])))
                self.c["stripped_bursts"] += 1
            else:
                out_seg = self.seg(out)
            # fork
            p_fork = p["p_fork"] if depth == 0 else p["p_fork_child"]
            if depth < p["max_depth"] and self.r.random() < p_fork:
                width = int(self.mix(p["fork_width"]))
                self.c["forks"] += 1
                if depth > 0:
                    self.c["nested_forks"] += 1
                results = []
                cend = end_t
                for _ in range(width):
                    csid = self.sid()
                    self.c["fork_children"] += 1
                    cstart = end_t + self.r.uniform(0.0, 1.5)
                    task_n = self.uni(p["child_task_tok"])
                    task = self.seg(task_n)
                    fits = (
                        L + self.seglen[out_seg] + task_n + p["summary_tok"][1]
                        < threshold
                    )
                    if self.r.random() < p["prefix_fork_frac"] and fits:
                        self.c["prefix_forks"] += 1
                        cbase = prompt + [out_seg]
                        ctype = atype
                    else:
                        self.c["fresh_forks"] += 1
                        cbase = [
                            self.core,
                            self.explore["tools"],
                            base[2] if len(base) > 2 else base[-1],
                        ]
                        ctype = self.explore
                    ct = int(self.mix(p["child_turns"]))
                    e = self.run_agent(
                        cstart,
                        csid,
                        cbase,
                        cbase + [task],
                        ctype,
                        depth + 1,
                        ct,
                        window,
                        threshold,
                        no_compact,
                    )
                    cend = max(cend, e)
                    results.append(self.uni(p["child_result_tok"]))
                room = window - L - self.seglen[out_seg] - self.margin
                if sum(results) > room:  # keep the resumed prompt inside the window
                    scale = max(0.0, room) / sum(results)
                    results = [max(1, int(x * scale)) for x in results]
                    self.c["truncated_tool_results"] += 1
                results = [self.seg(x) for x in results]
                bounds.append(len(prompt))
                prompt = prompt + [out_seg] + results
                cached = L + out
                t = cend + self.mix(p["gaps_s"])
                continue
            tool = int(self.mix(p["tool_tok"]))
            if tool >= 30000:
                self.c["dumps_ge_30k"] += 1
            if self.r.random() < p["p_user_interject"]:
                tool += self.logn(p["user_tok"])
            room = window - L - self.seglen[out_seg] - self.margin
            if tool > room:
                tool = max(1, room)
                self.c["truncated_tool_results"] += 1
            bounds.append(len(prompt))
            prompt = prompt + [out_seg, self.seg(tool)]
            cached = L + out
            if bounds and self.r.random() < p["p_rewind"]:
                self.c["rewinds"] += 1
                cut = self.r.choice(bounds)
                prompt = prompt[:cut] + [self.seg(self.logn(p["user_tok"]))]
                bounds = [b for b in bounds if b < cut]
                cached = self.plen(prompt[:cut])
            t = end_t + self.mix(p["gaps_s"])
        return end_t

    def agent_session(self, t0):
        p = self.p
        atype = self.wchoice([(a["weight"], a) for a in self.types])
        proj = self.seg(self.logn(p["proj_tok"]))
        base = [self.core, atype["tools"], proj]
        first = self.seg(self.logn(p["first_user_tok"]))
        nturns = int(self.mix(p["turns"]))
        window = self.wchoice(p["windows"])
        threshold = int(window * self.r.uniform(*p["compact_at"]))
        no_compact = self.r.random() < p["p_no_compact"]
        if no_compact:
            threshold = int(window * 0.97)
        sid = self.sid()
        n0 = len(self.reqs)
        self.run_agent(
            t0,
            sid,
            base,
            base + [first],
            atype,
            0,
            nturns,
            window,
            threshold,
            no_compact,
        )
        mine = [r for r in self.reqs[n0:] if r["sid"] == sid]
        if len(mine) > 200:
            self.c["sessions_over_200_turns"] += 1
        if any(sum(n for _, n in r["segs"]) > 524288 for r in mine):
            self.c["sessions_over_512k"] += 1

    def chat(self):
        cp = self.p["chat"]
        n = cp["n_sessions"]
        if not n:
            return
        sys_segs = [self.seg(self.uni(cp["sys_tok"])) for _ in range(cp["sys_prompts"])]
        win = self.p["session_window_s"]
        for _ in range(n):
            t = self.r.uniform(0.0, win)
            sid = self.sid()
            prompt = [self.r.choice(sys_segs), self.seg(self.logn(cp["user_tok"]))]
            nt = int(self.mix(cp["turns"]))
            for k in range(nt):
                out = self.logn(cp["out_tok"])
                self.emit(t, sid, k + 1, prompt, out, chat=True)
                t += self.service(self.plen(prompt), out) + self.mix(cp["gaps_s"])
                prompt = prompt + [self.seg(out), self.seg(self.logn(cp["user_tok"]))]

    def adversarial(self):
        a = self.p["adversarial"]
        r = self.r
        sys_segs = [self.seg(self.uni(a["sys_tok"])) for _ in range(a["n_sys"])]
        hit = {T: 0 for T in a["T"]}
        cross = 0
        total = 0
        for i in range(a["n_sessions"]):
            T = a["T"][i % len(a["T"])]
            sid = self.sid()
            t = r.uniform(0.0, a["window_s"])
            decode_cross = r.random() < a["decode_cross_frac"]
            prompt = [r.choice(sys_segs)]
            L = self.plen(prompt)
            nt = r.randint(*a["turns"])
            prev_out = None
            for k in range(nt):
                if prev_out is not None:
                    prompt = prompt + [prev_out]
                    L = self.plen(prompt)
                out = r.randint(*a["out_small"])
                n = (L + 16 + (out if decode_cross else 0)) // T + 1
                while r.random() > a["extra_slabs_geom_p"]:
                    n += 1
                target = n * T + 1
                if target + 64 > a["max_ctx"]:
                    break
                new = (target - out if decode_cross else target) - L
                prompt = prompt + [self.seg(new)]
                L = self.plen(prompt)
                self.emit(t, sid, k + 1, prompt, out)
                total += 1
                if decode_cross:
                    cross += 1
                elif L % T == 1:
                    hit[T] += 1
                t += self.service(new, out) + r.uniform(*a["gap_s"])
                prev_out = self.seg(out)
        # tiny requests interleaved with everything (unique prompts, no sharing)
        for _ in range(a["n_tiny"]):
            sid = self.sid()
            self.emit(
                r.uniform(0.0, a["window_s"] * 2),
                sid,
                1,
                [self.seg(r.randint(*a["tiny_tok"]))],
                r.randint(*a["tiny_out"]),
            )
        # long single requests whose length is also n*T+1
        for i in range(a["n_long"]):
            T = a["T"][i % len(a["T"])]
            sid = self.sid()
            n = r.randint(*a["long_tok"]) // T
            target = min(n * T + 1, (a["max_ctx"] - 1) // T * T + 1)
            s = r.choice(sys_segs)
            self.emit(
                r.uniform(0.0, a["window_s"] * 2),
                sid,
                1,
                [s, self.seg(target - self.seglen[s])],
                r.randint(*a["long_out"]),
            )
            hit[T] += 1
        self.adv_check = {
            "boundary_sessions_requests": total,
            "prompt_len_mod_T_eq_1": hit,
            "prompt_plus_out_eq_nT_plus_1": cross,
        }

    def run(self):
        p = self.p
        self.setup()
        self.adv_check = None
        for _ in range(p["n_agent_sessions"]):
            self.agent_session(self.r.uniform(0.0, p["session_window_s"]))
        self.chat()
        if p["adversarial"]:
            self.adversarial()
        return self.reqs


def generate(name: str, out_dir: Path, seed: int | None = None) -> dict:
    """Write profile `name` as `<out_dir>/<name>.jsonl`; returns the meta."""
    p = dict(PROFILES[name])
    if seed is not None:
        p["seed"] = seed
    g = Gen(p)
    reqs = g.run()
    params = {
        "generator": VERSION,
        "profile": name,
        **p,
        "edge_counters": g.c,
        "adversarial_check": g.adv_check,
    }
    return traces.write(
        out_dir, name, reqs, params, {"kind": "synthetic", "generator": VERSION}
    )
