#!/usr/bin/env python3
"""Startup resolver for the Thor lever registry (profiles/thor.json). Stdlib only; used by both start.sh files.

  lever_resolve.py --engine cuda|fork --profile "default +c2_lazyfill:k=16 -tempquant" --ckpt DIR [--binary EXE]
                   [--avail-gib N] [--registry thor.json] [--format shell|header|json]

Spec grammar: [profile-name] then +lever[:p=v,...] / -lever tokens. Explicit environment variables that start.sh has always
honoured (SEQMAX, SPEC, OVERLAY, CTX, VISION, DSPARK, DRAFT_N, P_MIN, HOST, PORT) override the profile and are listed as such.
The resolver NEVER silently drops a lever: every removal, shrink or refusal is printed. Exit 0 = resolved, 2 = refused.
Output 'shell' = lines for `eval`: setting assignments, `export` lines and RESOLVED_ARGS=(...); the header goes to stderr.
"""
import argparse, json, mmap, os, shlex, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNNABLE = ("default", "opt-in", "gate-pending")


class Refused(Exception):
    pass


def load(path):
    return json.load(open(path))


def parse_spec(spec):
    toks = spec.split()
    name = "default"
    if toks and toks[0][0] not in "+-":
        name = toks.pop(0)
    add, rm = [], []
    for t in toks:
        if t[0] not in "+-":
            raise Refused(f"bad token '{t}' in PROFILE (expected +lever[:p=v] or -lever)")
        body = t[1:]
        lid, _, ps = body.partition(":")
        params = dict(p.split("=", 1) for p in ps.split(",") if p) if ps else {}
        (add if t[0] == "+" else rm).append((lid, params))
    return name, add, rm


def split_entry(e):   # "c2_lazyfill:k=16" -> (id, {k: 16})
    lid, _, ps = e.partition(":")
    return lid, (dict(p.split("=", 1) for p in ps.split(",") if p) if ps else {})


def num(v):
    try:
        f = float(v)
        return int(f) if f == int(f) and "." not in str(v) else f
    except (TypeError, ValueError):
        return v


def bin_has(binary, s):
    with open(binary, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        return m.find(s.encode()) >= 0


def resolve(reg, engine, spec, ckpt, binary=None, avail_gib=None, env=None):
    env = os.environ if env is None else env
    notes, warns = [], []
    name, add, rm = parse_spec(spec)
    if name not in reg["profiles"]:
        raise Refused(f"unknown profile '{name}' (known: {', '.join(reg['profiles'])})")
    prof = reg["profiles"][name]
    L = reg["levers"]
    sel = {}    # id -> params
    for e in prof["levers"].get(engine, []):
        lid, ps = split_entry(e)
        sel[lid] = {k: num(v) for k, v in ps.items()}
    modified = bool(add or rm)
    # ---- legacy env knobs (kept so every documented invocation behaves as before)
    def drop(lid, why):
        if lid in sel:
            del sel[lid]; notes.append(f"lever {lid} OFF: {why}")
    if engine == "cuda":
        if env.get("OVERLAY", "1") == "0":
            drop("dense_nvfp4_gptq", "OVERLAY=0")
        if "SPEC" in env:
            n = int(env["SPEC"] or 0)
            if n <= 0:
                drop("dspark", "SPEC=0")
            elif "dspark" in sel:
                sel["dspark"]["k"] = n; notes.append(f"dspark k={n} from SPEC")
    else:
        if env.get("DSPARK") == "1" and "fork_dspark" not in sel:
            sel["fork_dspark"] = {}; notes.append("lever fork_dspark ON: DSPARK=1")
        if env.get("VISION") == "0":
            drop("fork_vision", "VISION=0")
        if env.get("VISION") == "1" and "fork_vision" not in sel:
            sel["fork_vision"] = {}
        for k, p in (("DRAFT_N", "draft_n"), ("P_MIN", "p_min")):
            if k in env and "fork_dspark" in sel:
                sel["fork_dspark"][p] = num(env[k])
    # ---- explicit +/- tokens
    for lid, ps in rm:
        if lid not in L:
            raise Refused(f"unknown lever '{lid}' in -{lid}")
        if lid in sel:
            del sel[lid]; notes.append(f"lever {lid} OFF: -{lid}")
    for lid, ps in add:
        if lid not in L:
            raise Refused(f"unknown lever '{lid}' (known: {', '.join(k for k, v in L.items() if v['kind'] == 'runtime')})")
        sel[lid] = {**sel.get(lid, {}), **{k: num(v) for k, v in ps.items()}}
    # ---- validity: engine, status, params
    for lid, ps in sel.items():
        lv = L[lid]
        if lv["kind"] != "runtime" or engine not in lv["engines"]:
            raise Refused(f"lever {lid}: not a runtime lever for engine {engine} (kind {lv['kind']}, engines {lv['engines']})")
        if lv["status"] not in RUNNABLE:
            raise Refused(f"lever {lid}: status {lv['status']} -- gate {lv['gate']['id']}: {lv['gate']['verdict']} ({lv['gate']['doc']})")
        for pk, pv in ps.items():
            d = lv.get("params", {}).get(pk)
            if d is None:
                raise Refused(f"lever {lid}: unknown parameter {pk}")
            if not (d["min"] <= pv <= d["max"]):
                raise Refused(f"lever {lid}: {pk}={pv} outside [{d['min']}, {d['max']}]")
        for pk, d in lv.get("params", {}).items():
            ps.setdefault(pk, d["default"])
    # dependents of a removed lever are removed visibly, not silently
    changed = True
    while changed:
        changed = False
        for lid in list(sel):
            miss = [r for r in L[lid].get("requires", []) if r not in sel]
            if miss and (lid in (x for x, _ in add)):
                raise Refused(f"lever {lid} requires {', '.join(miss)}, which is not on")
            if miss:
                del sel[lid]; changed = True; notes.append(f"lever {lid} OFF: it requires {', '.join(miss)} (not on)")
    for lid, ps in sel.items():
        for pr in L[lid].get("param_requires", []):
            v = ps.get(pr["param"])
            if v is not None and v > pr["gt"] and not all(r in sel for r in pr["requires"]):
                raise Refused(f"lever {lid}: {pr['param']}={v} requires {', '.join(pr['requires'])}: {pr['reason']}")
    # conflicts
    for lid in list(sel):
        for c in L[lid].get("conflicts", []):
            if c["with"] in sel and lid in sel:
                explicit = (c["with"] == "fork_vision" and env.get("VISION") == "1") or any(x == c["with"] for x, _ in add)
                if c.get("soft") and not explicit:
                    del sel[c["with"]]; notes.append(f"lever {c['with']} OFF: soft conflict with {lid}: {c['reason']}")
                elif c.get("soft"):
                    warns.append(f"{lid} + {c['with']} both on: {c['reason']}")
                else:
                    raise Refused(f"conflict {lid} vs {c['with']}: {c['reason']}")
    # ---- capability probe of the binary
    if binary:
        for lid in sel:
            cap = L[lid].get("capability", {}).get("binary_string")
            if cap and not bin_has(binary, cap):
                raise Refused(f"lever {lid}: {binary} does not contain '{cap}' (built without it); refusing to run it silently without the lever")
    # ---- settings (env overrides profile)
    st = dict(prof.get("settings", {}).get(engine, {}))
    over = []
    for k in list(st) + (["SEQMAX"] if engine == "cuda" else ["CTX"]):
        if k in env and env[k] != "":
            v = num(env[k]) if isinstance(st.get(k), int) else env[k]
            if st.get(k) != v:
                over.append(f"{k}={env[k]} (env override; profile {st.get(k)})")
            st[k] = v
    # ---- memory budget
    fl = reg["floors"]; floor = fl["mem_available_after_load_gib"]
    ref_levers = [split_entry(e)[0] for e in reg["profiles"]["default"]["levers"].get(engine, [])]

    def resident(ids, params):
        t = 0.0
        for i in ids:
            c = L[i].get("costs", {})
            if c.get("resident_gib") is not None:
                t += c["resident_gib"]
            if c.get("resident_gib_per_k") is not None and i in params:
                t += c["resident_gib_per_k"] * params[i].get("k", 0)
        return t
    budget = {"floor_gib": floor, "status": "unchecked", "free_after_load_est_gib": None}
    ref_spec = next((r for r in fl["reference_free_after_load"] if r["engine"] == engine), None)
    if engine == "cuda" and ref_spec and st.get("SEQMAX") == ref_spec["seqmax"]:
        refcfg = {i: {"k": 0} for i in ref_levers}
        est = ref_spec["free_gib"] - (resident(list(sel), sel) - resident(ref_levers, refcfg))
        if "c2_lazyfill" in sel and est < floor:
            pk = L["c2_lazyfill"]["costs"]["resident_gib_per_k"]
            k0 = sel["c2_lazyfill"]["k"]; k1 = k0 - int((floor - est) / pk + 0.999)
            if k1 < 1:
                raise Refused(f"memory: c2_lazyfill k={k0} cannot fit above the {floor} GiB floor (estimated free {est:.1f} GiB at seqmax {st['SEQMAX']})")
            notes.append(f"memory budget: c2_lazyfill k shrunk {k0} -> {k1} (estimated free after load {est:.1f} GiB < floor {floor} GiB at seqmax {st['SEQMAX']})")
            sel["c2_lazyfill"]["k"] = k1
            est = ref_spec["free_gib"] - (resident(list(sel), sel) - resident(ref_levers, refcfg))
        budget.update(status="checked against the measured reference point", free_after_load_est_gib=round(est, 2))
        if est < floor:
            raise Refused(f"memory: estimated free after load {est:.1f} GiB < floor {floor} GiB with no budgeted lever to shrink")
    elif engine == "cuda":
        budget["status"] = f"unchecked: no measured reference at SEQMAX={st.get('SEQMAX')}; the engine's own auto-clamp (V41_LF_RESERVE_GIB={floor}) applies"
    else:
        budget["status"] = "unchecked: fork start.sh checks MemAvailable against shard size + 8 GiB itself"
    nv = [(i, L[i]["costs"].get("nvme_gb_per_token")) for i in sel if L[i].get("costs", {}).get("nvme_gb_per_token") is not None]
    io = {"status": "unchecked: Engram-safe rate " + ("unmeasured" if fl.get("engram_safe_nvme_gb_s") is None else str(fl["engram_safe_nvme_gb_s"])) +
          "; C2-E clause c3 (Engram p95 <= 2.5 ms) is the gate", "declared_gb_per_token": {i: v for i, v in nv}}
    if any(v is None for i in sel for v in [L[i].get("costs", {}).get("nvme_gb_per_token", 0)]):
        io["status"] += "; some levers declare nvme_gb_per_token = null (unmeasured)"
    # ---- environment, args, settings
    env_out, args = {}, []
    for lid, ps in sel.items():
        lv = L[lid]
        for k, v in lv.get("env", {}).items():
            env_out[k] = str(v).format(**ps)
        for k, d in lv.get("env_paths", {}).items():
            cands = [c.format(CKPT=ckpt) for c in d["first_existing"]]
            hit = next((c for c in cands if os.path.isdir(c)), None)
            if hit is None and d.get("required"):
                if env.get("OVERLAY_DIR"):
                    hit = env["OVERLAY_DIR"]
                    if not os.path.isdir(hit):
                        raise Refused(f"lever {lid}: OVERLAY_DIR {hit} is not a directory")
                else:
                    raise Refused(f"lever {lid} is on but none of {cands} exists")
            if env.get("OVERLAY_DIR") and k == "DSV4_NVFP4_OVERLAY":
                hit = env["OVERLAY_DIR"]
            if hit:
                env_out[k] = hit
        args += [str(a).format(**ps) for a in lv.get("args", [])]
    for lid, lv in L.items():            # explicitly-off levers with an off switch
        if lid not in sel and lv["kind"] == "runtime" and engine in lv["engines"] and lid in ref_levers + [x for x, _ in rm]:
            for k, v in lv.get("off_env", {}).items():
                env_out.setdefault(k, v)
    if engine == "fork":
        st["VISION"] = 1 if "fork_vision" in sel else 0
        st["DSPARK"] = 1 if "fork_dspark" in sel else 0
        d = sel.get("fork_dspark", {})
        st["DRAFT_N"] = d.get("draft_n", 3); st["P_MIN"] = d.get("p_min", 0.5)
    if engine == "cuda":
        st["SPEC"] = sel["dspark"]["k"] if "dspark" in sel else 0
        st["OVERLAY"] = 1 if "dense_nvfp4_gptq" in sel else 0
    # ---- tier
    if prof.get("tier") == "pending-gate":
        tier = "pending-gate (profile not yet gated as a combination)"
    elif modified:
        tier = "untested combination (profile edited on the command line / env)"
    else:
        tier = prof.get("tier", "gated")
    if any(L[i]["status"] == "gate-pending" for i in sel) and not tier.startswith("untested") and not tier.startswith("pending"):
        tier = "untested combination (contains gate-pending lever)"
    return {"engine": engine, "profile": name, "spec": spec, "tier": tier, "levers": sel, "settings": st, "env": env_out, "args": args,
            "notes": notes, "warnings": warns, "overrides": over, "budget": budget, "io": io,
            "lever_status": {i: L[i]["status"] for i in sel}}


def header(r):
    h = [f"[runner] engine={r['engine']} profile='{r['spec'] or r['profile']}' tier: {r['tier']}"]
    h.append("[runner] levers: " + (", ".join(f"{i}{'(' + ','.join(f'{k}={v}' for k, v in p.items()) + ')' if p else ''} [{r['lever_status'][i]}]" for i, p in r["levers"].items()) or "none"))
    h.append("[runner] settings: " + " ".join(f"{k}={v}" for k, v in r["settings"].items()))
    if r["env"]:
        h.append("[runner] env: " + " ".join(f"{k}={v}" for k, v in r["env"].items()))
    if r["args"]:
        h.append("[runner] extra args: " + " ".join(r["args"]))
    h.append(f"[runner] memory: floor {r['budget']['floor_gib']} GiB after load; {r['budget']['status']}"
             + (f"; estimated free after load {r['budget']['free_after_load_est_gib']} GiB" if r["budget"]["free_after_load_est_gib"] is not None else ""))
    h.append(f"[runner] io: {r['io']['status']}")
    h += [f"[runner] note: {n}" for n in r["notes"]] + [f"[runner] override: {o}" for o in r["overrides"]] + [f"[runner] WARNING: {w}" for w in r["warnings"]]
    return "\n".join(h)


def shell(r):
    out = [f"{k}={shlex.quote(str(v))}" for k, v in r["settings"].items()]
    out += [f"export {k}={shlex.quote(str(v))}" for k, v in r["env"].items()]
    out.append("RESOLVED_ARGS=(" + " ".join(shlex.quote(a) for a in r["args"]) + ")")
    out.append(f"RUNNER_HEADER={shlex.quote(header(r))}")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["cuda", "fork"])
    ap.add_argument("--profile", default="default")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--binary")
    ap.add_argument("--registry", default=str(HERE / "thor.json"))
    ap.add_argument("--format", default="shell", choices=["shell", "header", "json"])
    a = ap.parse_args(argv)
    try:
        r = resolve(load(a.registry), a.engine, a.profile, a.ckpt, a.binary)
    except Refused as e:
        print(f"[runner] REFUSED: {e}", file=sys.stderr)
        return 2
    print({"shell": shell, "header": header, "json": lambda x: json.dumps(x, indent=1)}[a.format](r))
    if a.format == "shell":
        print(header(r), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
