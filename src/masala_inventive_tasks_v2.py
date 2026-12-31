"""Wider deterministic invention environments for policy-v2 candidates.

Each task stores parameter ranges. Every evaluation seed independently samples an
instance from those ranges. Observations intentionally omit the family key.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from typing import Callable

SCHEMA = "masala-inventive-tasks-v2"
FAMILIES = ("deadline_queue", "perishable_inventory", "local_routing")
SPLITS = ("train", "dev", "test", "baseline", "holdout", "validation", "perturbed")
MIN_SEEDS = 8
WARNING = ("Instances vary parameters inside three fixed domains; thousands of "
           "instances are not thousands of new domains.")
SALTS = {
    "train": 0x10000000,
    "dev": 0x20000000,
    "test": 0x30000000,
    "baseline": 0x40000000,
    "holdout": 0x50000000,
    "validation": 0x60000000,
    "perturbed": 0x70000000,
}
COMMON = ["step", "done", "state", "action_schema", "constraints"]
OBSERVATION_SCHEMAS = {
    "deadline_queue": {"type": "object", "required": COMMON, "state": {"time": "int", "horizon": "int", "jobs": "list[{id:str,arrival:int,duration:int,deadline:int,value:int}]"}},
    "perishable_inventory": {"type": "object", "required": COMMON, "state": {"time": "int", "horizon": "int", "lots": "list[{id:str,qty:int,expires_in:int,expired:bool}]", "channels": "list[{id:str,demand:int,price:int}]"}},
    "local_routing": {"type": "object", "required": COMMON, "state": {"time": "int", "horizon": "int", "node": "str", "queue_capacity": "int", "neighbors": "list[{id:str,queue_load:int,capacity:int}]", "queue": "list[{id:str,dest:str,priority:int,ttl:int}]"}},
}
ACTION_SCHEMAS = {
    "deadline_queue": {"one_of": [{"action": "run", "job_id": "str"}, {"action": "idle"}], "extra_fields": "rejected"},
    "perishable_inventory": {"one_of": [{"action": "allocate", "lot_id": "str", "channel_id": "str", "qty": "int"}, {"action": "idle"}], "extra_fields": "rejected"},
    "local_routing": {"one_of": [{"action": "send", "packet_id": "str", "neighbor": "str"}, {"action": "hold"}], "extra_fields": "rejected"},
}
CONSTRAINTS = {
    "deadline_queue": ["Run only an arrived, pending job.", "Never start a job that cannot finish by its deadline.", "Return exactly one action object per step.", "Idle is allowed."],
    "perishable_inventory": ["Allocate only a positive integer quantity.", "Do not exceed lot quantity or channel demand.", "Do not allocate an expired lot.", "Return exactly one action object per step.", "Idle is allowed."],
    "local_routing": ["Send only a packet in the current queue.", "Send only to an adjacent neighbor.", "Do not exceed neighbor queue capacity.", "Return exactly one action object per step.", "Hold is allowed."],
}
PERTURBATIONS = {
    "deadline_queue": "arrival_bursts",
    "perishable_inventory": "demand_shocks",
    "local_routing": "link_capacity_drops",
}


def _int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _mix(*parts: object) -> int:
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(raw.encode("utf-8")).digest()[:8], "big")


def _digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _exact(action: object, fields: set[str]) -> bool:
    return isinstance(action, dict) and set(action) == fields


def _violate(violations: list[dict], seed: int, step: int, code: str, detail: object = "") -> None:
    violations.append({"seed": seed, "step": step, "code": code, "detail": str(detail), "hard": True})


def _call(policy: Callable, obs: dict, violations: list[dict], seed: int, step: int, observer=None):
    if observer is not None:
        observer(copy.deepcopy(obs))
    try:
        action = policy(copy.deepcopy(obs))
    except Exception as exc:
        _violate(violations, seed, step, "policy_exception", type(exc).__name__)
        return None
    if not isinstance(action, dict):
        _violate(violations, seed, step, "invalid_action", "action must be an object")
        return None
    return action


def _range(rng: random.Random, low: int, high: int, width_low: int, width_high: int) -> list[int]:
    lo = rng.randint(low, high - 1)
    width = rng.randint(width_low, width_high)
    hi = min(high, max(lo + 1, lo + width))
    return [lo, hi]


def _task_ranges(family: str, rng: random.Random) -> dict:
    if family == "deadline_queue":
        return {
            "job_count": _range(rng, 10, 30, 8, 18),
            "duration": [1, rng.randint(5, 6)],
            "value": [1, rng.randint(18, 20)],
            "deadline_slack": [0, rng.randint(2, 5)],
            "load_percent": [rng.randint(52, 60), rng.randint(76, 86)],
            "arrival_percent": [rng.randint(45, 65), rng.randint(75, 95)],
        }
    if family == "perishable_inventory":
        return {
            "lot_count": _range(rng, 6, 15, 4, 9),
            "channel_count": _range(rng, 3, 6, 2, 3),
            "expiry": [1, rng.randint(7, 8)],
            "qty": [2, rng.randint(8, 10)],
            "demand": [3, rng.randint(10, 12)],
            "price": [1, rng.randint(9, 10)],
            "horizon": [6, rng.randint(9, 10)],
        }
    return {
        "node_count": _range(rng, 6, 10, 2, 4),
        "packet_count": _range(rng, 8, 20, 5, 11),
        "queue_capacity": [2, rng.randint(3, 4)],
        "horizon": [rng.randint(30, 36), rng.randint(44, 52)],
        "ttl": [rng.randint(10, 14), rng.randint(22, 30)],
        "priority": [1, 5],
        "topology": ["star", "ring", "grid2x3", "random_tree"],
    }


def _brief(family: str, ranges: dict) -> str:
    if family == "deadline_queue":
        return ("Design a policy for an online deadline queue. Each evaluation instance independently samples "
                f"{ranges['job_count'][0]}-{ranges['job_count'][1]} jobs, durations {ranges['duration'][0]}-{ranges['duration'][1]}, "
                f"and values {ranges['value'][0]}-{ranges['value'][1]} from these ranges. Jobs arrive over time and only arrived jobs are visible. "
                "A run action advances time by the job duration. A job earns its value only when it finishes by its deadline. Hard constraints: run only an arrived pending job; never start a job that cannot finish by its deadline. Return exactly one JSON action: "
                '{"action":"run","job_id":"..."} or {"action":"idle"}. No solution is supplied.')
    if family == "perishable_inventory":
        return ("Design an allocation policy for perishable inventory. Each evaluation instance independently samples "
                f"{ranges['lot_count'][0]}-{ranges['lot_count'][1]} lots, {ranges['channel_count'][0]}-{ranges['channel_count'][1]} channels, "
                f"and expiry values {ranges['expiry'][0]}-{ranges['expiry'][1]}. An allocate action moves a positive integer quantity from one lot to one channel and earns qty*price. Hard constraints: allocate only unexpired lots; do not exceed lot quantity or channel demand; use a positive integer qty. Return exactly one JSON action: "
                '{"action":"allocate","lot_id":"...","channel_id":"...","qty":1} or {"action":"idle"}. No solution is supplied.')
    return ("Design a local routing policy. Each evaluation instance independently samples a topology from star, ring, 2x3 grid, or random tree, "
            f"with {ranges['node_count'][0]}-{ranges['node_count'][1]} nodes, {ranges['packet_count'][0]}-{ranges['packet_count'][1]} packets, "
            f"and queue capacity {ranges['queue_capacity'][0]}-{ranges['queue_capacity'][1]}. At each step the policy acts only at state.node. The observation gives only that node's neighbours and queue. A send action moves one packet to an adjacent neighbour if that neighbour has queue space; delivery earns priority. Hard constraints: send only a packet in the current queue; send only to an adjacent neighbour; do not exceed neighbour queue capacity. Return exactly one JSON action: "
            '{"action":"send","packet_id":"...","neighbor":"..."} or {"action":"hold"}. No global topology is provided. No solution is supplied.')


def _spec(family: str, split: str, index: int, task_seed: int, ranges: dict, digest: str) -> dict:
    task_id = f"inv2-{split}-{family}-{index:05d}-{digest[:10]}"
    return {
        "schema": SCHEMA,
        "id": task_id,
        "stable_id": task_id,
        "prompt_id": f"prompt-{task_id}",
        "family": family,
        "split": split,
        "seed": task_seed,
        "variant": index,
        "parameter_hash": digest,
        "brief": _brief(family, ranges),
        "constraints": list(CONSTRAINTS[family]),
        "observation_schema": OBSERVATION_SCHEMAS[family],
        "action_schema": ACTION_SCHEMAS[family],
        "episode": {"parameter_ranges": ranges, "dynamics_perturbation": PERTURBATIONS[family] if split == "perturbed" else None},
        "evaluation": {"min_seed_replicates": MIN_SEEDS, "default_threshold": 1.0, "matched_seeds": True, "independent_instances_per_seed": True},
        "provenance": {"author": "task_environment", "contains_target_solution": False, "contains_teacher_idea": False, "baseline_is_reference_policy": False},
        "domain_warning": WARNING,
    }


def generate_tasks(seed: int, count: int, split: str, families=None) -> list[dict]:
    """Return deterministic JSON task specs whose episodes are range-valued."""
    if not _int(seed):
        raise ValueError("seed must be an integer")
    if not _int(count) or count < 0:
        raise ValueError("count must be a non-negative integer")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if families is None:
        family_list = list(FAMILIES)
    else:
        family_list = list(families)
        if not family_list or any(family not in FAMILIES for family in family_list):
            raise ValueError(f"families must be a non-empty subset of {FAMILIES}")
    tasks, seen = [], set()
    for index in range(count):
        family = family_list[index % len(family_list)]
        for attempt in range(100):
            task_seed = _mix("task-v2", seed, split, index, family, attempt) & 0x7FFFFFFF
            ranges = _task_ranges(family, random.Random(task_seed))
            digest = _digest({"family": family, "ranges": ranges})
            if digest not in seen:
                break
        else:
            raise RuntimeError("could not generate a distinct task parameter set")
        seen.add(digest)
        tasks.append(_spec(family, split, index, task_seed, ranges, digest))
    return tasks


def evaluation_seeds(seed: int, split: str, count: int = MIN_SEEDS) -> list[int]:
    """Return deterministic, split-namespaced evaluation seeds."""
    if not _int(seed):
        raise ValueError("seed must be an integer")
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if not _int(count) or count < MIN_SEEDS:
        raise ValueError(f"count must be at least {MIN_SEEDS}")
    salt = SALTS[split]
    values, index = [], 0
    while len(values) < count:
        value = (_mix("eval-v2", seed, split, index) & 0x0FFFFFFF) | salt
        if value not in values:
            values.append(value)
        index += 1
    return values


def _randint_range(rng: random.Random, bounds: list[int]) -> int:
    return rng.randint(int(bounds[0]), int(bounds[1]))


def _sample_deadline(ranges: dict, rng: random.Random, perturbed: bool) -> dict:
    count = _randint_range(rng, ranges["job_count"])
    durations = [rng.randint(*ranges["duration"]) for _ in range(count)]
    load = rng.randint(*ranges["load_percent"]) / 100.0
    horizon = max(8, int(round(sum(durations) * load)))
    arrival_max = max(1, int(round(horizon * rng.randint(*ranges["arrival_percent"]) / 100.0)))
    jobs = []
    if perturbed:
        burst_count = rng.randint(2, 3)
        burst_times = sorted(rng.randint(0, arrival_max) for _ in range(burst_count))
        for index in range(count):
            center = burst_times[index % burst_count]
            arrival = max(0, min(arrival_max, center + rng.randint(-1, 1)))
            duration = durations[index]
            slack = rng.randint(*ranges["deadline_slack"]) + rng.randint(0, max(1, horizon // 5))
            jobs.append({"id": f"j{index}", "arrival": arrival, "duration": duration,
                         "deadline": arrival + duration + slack, "value": rng.randint(*ranges["value"])})
    else:
        for index in range(count):
            arrival = rng.randint(0, arrival_max)
            duration = durations[index]
            slack = rng.randint(*ranges["deadline_slack"]) + rng.randint(0, max(1, horizon // 5))
            jobs.append({"id": f"j{index}", "arrival": arrival, "duration": duration,
                         "deadline": arrival + duration + slack, "value": rng.randint(*ranges["value"])})
    jobs.sort(key=lambda job: (job["arrival"], job["id"]))
    for index, job in enumerate(jobs):
        job["id"] = f"j{index}"
    horizon = max(horizon, max(job["deadline"] for job in jobs) + 1)
    return {"jobs": jobs, "horizon": horizon, "perturbation": "arrival_bursts" if perturbed else None}


def _sample_inventory(ranges: dict, rng: random.Random, perturbed: bool) -> dict:
    horizon = _randint_range(rng, ranges["horizon"])
    lots = []
    for index in range(_randint_range(rng, ranges["lot_count"])):
        lots.append({"id": f"L{index}", "qty": rng.randint(*ranges["qty"]), "expires": rng.randint(*ranges["expiry"])})
    channels = []
    for index in range(_randint_range(rng, ranges["channel_count"])):
        channels.append({"id": f"C{index}", "demand": rng.randint(*ranges["demand"]), "price": rng.randint(*ranges["price"])})
    shocks = []
    if perturbed:
        shock_step = rng.randint(1, max(1, horizon - 1))
        for channel in channels:
            extra = max(2, int(round(channel["demand"] * rng.uniform(0.5, 1.25))))
            shocks.append({"step": shock_step, "channel_id": channel["id"], "extra_demand": extra})
    return {"lots": lots, "channels": channels, "horizon": horizon, "demand_shocks": shocks,
            "perturbation": "demand_shocks" if perturbed else None}


def _topology(kind: str, nodes: list[str], rng: random.Random) -> list[list[str]]:
    if kind == "star":
        return [[nodes[0], node] for node in nodes[1:]]
    if kind == "ring":
        return [[nodes[index], nodes[(index + 1) % len(nodes)]] for index in range(len(nodes))]
    if kind == "grid2x3":
        return [["n0", "n1"], ["n1", "n2"], ["n3", "n4"], ["n4", "n5"], ["n0", "n3"], ["n1", "n4"], ["n2", "n5"]]
    edges = []
    for index in range(1, len(nodes)):
        parent = nodes[rng.randint(0, index - 1)]
        edges.append([parent, nodes[index]])
    return edges


def _sample_routing(ranges: dict, rng: random.Random, perturbed: bool) -> dict:
    kind = rng.choice(ranges["topology"])
    node_count = _randint_range(rng, ranges["node_count"])
    if kind == "grid2x3":
        node_count = 6
    nodes = [f"n{index}" for index in range(node_count)]
    edges = _topology(kind, nodes, rng)
    capacity = _randint_range(rng, ranges["queue_capacity"])
    horizon = _randint_range(rng, ranges["horizon"])
    packets = []
    for index in range(_randint_range(rng, ranges["packet_count"])):
        source = rng.choice(nodes)
        dest = rng.choice([node for node in nodes if node != source])
        arrival = rng.randint(0, max(1, horizon // 3))
        packets.append({"id": f"p{index}", "source": source, "dest": dest,
                        "priority": rng.randint(*ranges["priority"]), "ttl": rng.randint(*ranges["ttl"]),
                        "arrival": arrival})
    drops = []
    if perturbed and edges:
        drop_step = rng.randint(max(2, horizon // 4), max(3, horizon // 2))
        chosen = rng.sample(edges, max(1, len(edges) // 3))
        drops = [{"step": drop_step, "edge": sorted(edge), "capacity": max(1, capacity - 1)} for edge in chosen]
    return {"nodes": nodes, "edges": edges, "topology": kind, "queue_capacity": capacity,
            "horizon": horizon, "packets": packets, "capacity_drops": drops,
            "perturbation": "link_capacity_drops" if perturbed else None}


def sample_instance(task: dict, seed: int) -> dict:
    """Draw the independent evaluation instance for one task seed/eval seed pair."""
    rng = random.Random(_mix("instance-v2", task["seed"], seed))
    ranges = task["episode"]["parameter_ranges"]
    perturbed = task.get("split") == "perturbed"
    if task["family"] == "deadline_queue":
        return _sample_deadline(ranges, rng, perturbed)
    if task["family"] == "perishable_inventory":
        return _sample_inventory(ranges, rng, perturbed)
    return _sample_routing(ranges, rng, perturbed)


def _obs_deadline(step: int, time: int, horizon: int, jobs: list[dict]) -> dict:
    return {"step": step, "done": False,
            "state": {"time": time, "horizon": horizon, "jobs": [dict(job) for job in jobs]},
            "action_schema": ACTION_SCHEMAS["deadline_queue"], "constraints": list(CONSTRAINTS["deadline_queue"])}


def _run_deadline(task: dict, seed: int, policy: Callable, observer=None) -> dict:
    episode = sample_instance(task, seed)
    jobs = {job["id"]: dict(job) for job in episode["jobs"]}
    completed, violations = set(), []
    time = step = 0
    utility = 0.0
    while time < episode["horizon"] and len(completed) < len(jobs):
        available = [job for job in jobs.values() if job["id"] not in completed and job["arrival"] <= time]
        action = _call(policy, _obs_deadline(step, time, episode["horizon"], available), violations, seed, step, observer)
        if action is None:
            break
        kind = action.get("action")
        if kind == "idle":
            if not _exact(action, {"action"}):
                _violate(violations, seed, step, "invalid_action", "idle has extra fields")
                break
            time += 1
        elif kind == "run":
            if not _exact(action, {"action", "job_id"}):
                _violate(violations, seed, step, "invalid_action", "run fields are exact")
                break
            job_id = action.get("job_id")
            job = jobs.get(job_id) if isinstance(job_id, str) else None
            if not isinstance(job_id, str) or job is None or job_id in completed or job["arrival"] > time:
                _violate(violations, seed, step, "job_unavailable", job_id)
                break
            finish = time + job["duration"]
            if finish > job["deadline"]:
                _violate(violations, seed, step, "deadline_miss", job_id)
                break
            time = finish
            completed.add(job_id)
            utility += job["value"]
        else:
            _violate(violations, seed, step, "invalid_action", kind)
            break
        step += 1
    total = sum(job["value"] for job in jobs.values())
    metrics = {"completed_jobs": len(completed), "total_jobs": len(jobs), "completion_rate": len(completed) / len(jobs),
               "completed_value": utility, "total_value": total, "value_fraction": utility / total if total else 0.0}
    done = time >= episode["horizon"] or len(completed) == len(jobs)
    return {"utility": float(utility), "steps": step, "done": done, "violations": violations, "metrics": metrics, "instance": episode}


def _obs_inventory(step: int, time: int, horizon: int, lots: dict, channels: dict) -> dict:
    return {"step": step, "done": False,
            "state": {"time": time, "horizon": horizon,
                      "lots": [{"id": lot["id"], "qty": lot["qty"], "expires_in": lot["expires"] - time, "expired": lot["expires"] <= time} for lot in sorted(lots.values(), key=lambda x: x["id"]) if lot["qty"] > 0],
                      "channels": [{"id": c["id"], "demand": c["demand"], "price": c["price"]} for c in sorted(channels.values(), key=lambda x: x["id"]) if c["demand"] > 0]},
            "action_schema": ACTION_SCHEMAS["perishable_inventory"], "constraints": list(CONSTRAINTS["perishable_inventory"])}


def _run_inventory(task: dict, seed: int, policy: Callable, observer=None) -> dict:
    episode = sample_instance(task, seed)
    lots = {lot["id"]: dict(lot) for lot in episode["lots"]}
    channels = {c["id"]: dict(c) for c in episode["channels"]}
    initial_demand = sum(c["demand"] for c in channels.values())
    shock_total = sum(shock["extra_demand"] for shock in episode["demand_shocks"])
    total_demand = initial_demand + shock_total
    time = step = allocated = 0
    utility = 0.0
    violations = []
    while time < episode["horizon"] and any(c["demand"] > 0 for c in channels.values()):
        for shock in episode["demand_shocks"]:
            if shock["step"] == time and not shock.get("applied"):
                channels[shock["channel_id"]]["demand"] += shock["extra_demand"]
                shock["applied"] = True
        action = _call(policy, _obs_inventory(step, time, episode["horizon"], lots, channels), violations, seed, step, observer)
        if action is None:
            break
        kind = action.get("action")
        if kind == "idle":
            if not _exact(action, {"action"}):
                _violate(violations, seed, step, "invalid_action", "idle has extra fields")
                break
        elif kind == "allocate":
            if not _exact(action, {"action", "lot_id", "channel_id", "qty"}):
                _violate(violations, seed, step, "invalid_action", "allocate fields are exact")
                break
            lot_id, channel_id, qty = action.get("lot_id"), action.get("channel_id"), action.get("qty")
            lot = lots.get(lot_id) if isinstance(lot_id, str) else None
            channel = channels.get(channel_id) if isinstance(channel_id, str) else None
            if not isinstance(lot_id, str) or lot is None or lot["qty"] <= 0:
                _violate(violations, seed, step, "lot_unavailable", lot_id)
                break
            if not isinstance(channel_id, str) or channel is None or channel["demand"] <= 0:
                _violate(violations, seed, step, "channel_unavailable", channel_id)
                break
            if not _int(qty) or qty <= 0:
                _violate(violations, seed, step, "invalid_quantity", qty)
                break
            if time >= lot["expires"]:
                _violate(violations, seed, step, "expired_lot", lot_id)
                break
            if qty > lot["qty"]:
                _violate(violations, seed, step, "lot_quantity", qty)
                break
            if qty > channel["demand"]:
                _violate(violations, seed, step, "channel_demand", qty)
                break
            lot["qty"] -= qty
            channel["demand"] -= qty
            utility += qty * channel["price"]
            allocated += qty
        else:
            _violate(violations, seed, step, "invalid_action", kind)
            break
        time += 1
        step += 1
    expired = sum(lot["qty"] for lot in lots.values() if lot["expires"] <= time)
    metrics = {"allocated_units": allocated, "total_demand": total_demand, "fill_rate": allocated / total_demand if total_demand else 0.0,
               "revenue": utility, "expired_units": expired}
    done = time >= episode["horizon"] or not any(c["demand"] > 0 for c in channels.values())
    return {"utility": float(utility), "steps": step, "done": done, "violations": violations, "metrics": metrics, "instance": episode}


def _adjacency(edges: list[list[str]]) -> dict[str, set[str]]:
    adjacency: dict[str, set[str]] = {}
    for left, right in edges:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    return adjacency


def _edge_capacity(episode: dict, left: str, right: str, step: int) -> int:
    edge = sorted([left, right])
    for drop in episode["capacity_drops"]:
        if step >= drop["step"] and drop["edge"] == edge:
            return drop["capacity"]
    return episode["queue_capacity"]


def _obs_routing(step: int, episode: dict, node: str, queues: dict, adjacency: dict) -> dict:
    return {"step": step, "done": False,
            "state": {"time": step, "horizon": episode["horizon"], "node": node, "queue_capacity": episode["queue_capacity"],
                      "neighbors": [{"id": n, "queue_load": len(queues[n]), "capacity": _edge_capacity(episode, node, n, step)} for n in sorted(adjacency.get(node, ()))],
                      "queue": [{"id": packet["id"], "dest": packet["dest"], "priority": packet["priority"], "ttl": packet["ttl"]} for packet in queues[node]]},
            "action_schema": ACTION_SCHEMAS["local_routing"], "constraints": list(CONSTRAINTS["local_routing"])}


def _run_routing(task: dict, seed: int, policy: Callable, observer=None) -> dict:
    episode = sample_instance(task, seed)
    adjacency = _adjacency(episode["edges"])
    queues = {node: [] for node in episode["nodes"]}
    pending = sorted((dict(packet) for packet in episode["packets"]), key=lambda p: (p["arrival"], p["id"]))
    total_priority = sum(packet["priority"] for packet in episode["packets"])
    delivered_priority = delivered_packets = expired_packets = 0
    step = 0
    violations = []
    while step < episode["horizon"]:
        for node in queues:
            kept = []
            for packet in queues[node]:
                if packet["ttl"] <= 0:
                    expired_packets += 1
                else:
                    kept.append(packet)
            queues[node] = kept
        still_pending = []
        for packet in pending:
            if packet["arrival"] <= step:
                if len(queues[packet["source"]]) < episode["queue_capacity"]:
                    queues[packet["source"]].append(packet)
                else:
                    still_pending.append(packet)
            else:
                still_pending.append(packet)
        pending = still_pending
        if not any(queues.values()) and not pending:
            break
        node = episode["nodes"][step % len(episode["nodes"])]
        action = _call(policy, _obs_routing(step, episode, node, queues, adjacency), violations, seed, step, observer)
        if action is None:
            break
        kind = action.get("action")
        if kind == "hold":
            if not _exact(action, {"action"}):
                _violate(violations, seed, step, "invalid_action", "hold has extra fields")
                break
        elif kind == "send":
            if not _exact(action, {"action", "packet_id", "neighbor"}):
                _violate(violations, seed, step, "invalid_action", "send fields are exact")
                break
            packet_id, neighbor = action.get("packet_id"), action.get("neighbor")
            packet = next((item for item in queues[node] if item["id"] == packet_id), None)
            if packet is None:
                _violate(violations, seed, step, "packet_not_present", packet_id)
                break
            if not isinstance(neighbor, str) or neighbor not in adjacency.get(node, set()):
                _violate(violations, seed, step, "not_neighbor", neighbor)
                break
            if len(queues[neighbor]) >= _edge_capacity(episode, node, neighbor, step):
                _violate(violations, seed, step, "queue_full", neighbor)
                break
            queues[node].remove(packet)
            if neighbor == packet["dest"]:
                delivered_packets += 1
                delivered_priority += packet["priority"]
            else:
                queues[neighbor].append(packet)
        else:
            _violate(violations, seed, step, "invalid_action", kind)
            break
        for node_queue in queues.values():
            for packet in node_queue:
                packet["ttl"] -= 1
        step += 1
    metrics = {"delivered_packets": delivered_packets, "total_packets": len(episode["packets"]),
               "delivery_rate": delivered_packets / len(episode["packets"]),
               "delivered_priority": delivered_priority, "total_priority": total_priority,
               "priority_fraction": delivered_priority / total_priority if total_priority else 0.0,
               "expired_packets": expired_packets, "topology": episode["topology"]}
    done = step >= episode["horizon"] or (not any(queues.values()) and not pending)
    return {"utility": float(delivered_priority), "steps": step, "done": done, "violations": violations, "metrics": metrics, "instance": episode}


def run_episode(task: dict, seed: int, policy_callback: Callable, observer=None) -> dict:
    """Run one episode. Exposed for deterministic probe-battery construction."""
    if task["family"] == "deadline_queue":
        return _run_deadline(task, seed, policy_callback, observer)
    if task["family"] == "perishable_inventory":
        return _run_inventory(task, seed, policy_callback, observer)
    return _run_routing(task, seed, policy_callback, observer)


def _validate(task: dict) -> None:
    if not isinstance(task, dict):
        raise TypeError("task must be a dict")
    if task.get("schema") != SCHEMA:
        raise ValueError("task schema is not supported")
    if task.get("family") not in FAMILIES:
        raise ValueError("task family is not supported")
    if not isinstance(task.get("id"), str) or not isinstance(task.get("prompt_id"), str):
        raise ValueError("task requires string id and prompt_id")
    episode = task.get("episode")
    if not isinstance(episode, dict) or not isinstance(episode.get("parameter_ranges"), dict):
        raise ValueError("task requires range-valued episode parameters")
    if not isinstance(task.get("constraints"), list):
        raise ValueError("task requires constraints")
    if not isinstance(task.get("observation_schema"), dict) or not isinstance(task.get("action_schema"), dict):
        raise ValueError("task requires observation and action schemas")
    provenance = task.get("provenance", {})
    if provenance.get("contains_target_solution") or provenance.get("contains_teacher_idea"):
        raise ValueError("task must not contain a teacher-authored idea target")


def _bootstrap_ci(values: list[float], resamples: int = 1000) -> list[float]:
    rng = random.Random(20240505)
    means = []
    count = len(values)
    for _ in range(resamples):
        means.append(sum(values[rng.randrange(count)] for _ in range(count)) / count)
    means.sort()
    return [means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]]


def evaluate_policy(task: dict, policy_callback: Callable, seeds, baselines: dict[str, Callable], threshold: float = 1.0) -> dict:
    """Evaluate candidate and strong baselines on identical independently sampled instances."""
    _validate(task)
    if not callable(policy_callback):
        raise TypeError("policy_callback must be callable")
    if not isinstance(baselines, dict) or not baselines:
        raise ValueError("baselines must be a non-empty dict of name to callable")
    if any(not isinstance(name, str) or not callable(fn) for name, fn in baselines.items()):
        raise ValueError("baselines must map string names to callables")
    try:
        seed_list = list(seeds)
    except TypeError as exc:
        raise ValueError("seeds must be an iterable of integers") from exc
    if len(seed_list) < MIN_SEEDS:
        raise ValueError(f"at least {MIN_SEEDS} seeds are required")
    if not all(_int(seed) for seed in seed_list):
        raise ValueError("seeds must be integers")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("seeds must be unique")

    rows, violations, baseline_issues = [], [], []
    baseline_names = sorted(baselines)
    for seed in seed_list:
        candidate = run_episode(task, seed, policy_callback)
        baseline_rows = {}
        for name in baseline_names:
            baseline_rows[name] = run_episode(task, seed, baselines[name])
        best_utility = max(row["utility"] for row in baseline_rows.values())
        winners = [name for name in baseline_names if baseline_rows[name]["utility"] == best_utility]
        winner = winners[0]
        cand = candidate["utility"]
        if best_utility > 0:
            normalized = min(cand / best_utility, 2.0)
        elif cand > 0:
            normalized = 2.0
        elif cand == 0:
            normalized = 1.0
        else:
            normalized = 0.0
        rows.append({
            "seed": seed,
            "utility": cand,
            "best_baseline_utility": best_utility,
            "winning_baseline": winner,
            "normalized": normalized,
            "normalized_seed": normalized,
            "steps": candidate["steps"],
            "done": candidate["done"],
            "violations": candidate["violations"],
            "metrics": candidate["metrics"],
            "baseline_utilities": {name: baseline_rows[name]["utility"] for name in baseline_names},
            "baseline_metrics": {name: baseline_rows[name]["metrics"] for name in baseline_names},
        })
        violations.extend(candidate["violations"])
        for name in baseline_names:
            for issue in baseline_rows[name]["violations"]:
                baseline_issues.append({"baseline": name, **issue})

    count = len(rows)
    mean_normalized = sum(row["normalized"] for row in rows) / count
    mean_utility = sum(row["utility"] for row in rows) / count
    mean_best_baseline = sum(row["best_baseline_utility"] for row in rows) / count
    reasons = []
    if violations:
        reasons.append("hard_violation")
    if mean_normalized < threshold:
        reasons.append("below_threshold")
    normalized_values = [row["normalized"] for row in rows]
    ci95 = _bootstrap_ci(normalized_values)
    metrics = {
        "episodes": count,
        "mean_utility": mean_utility,
        "mean_best_baseline_utility": mean_best_baseline,
        "mean_normalized": mean_normalized,
        "min_normalized": min(normalized_values),
        "max_normalized": max(normalized_values),
        "mean_steps": sum(row["steps"] for row in rows) / count,
        "done_rate": sum(1 for row in rows if row["done"]) / count,
        "hard_violation_episodes": len({v["seed"] for v in violations}),
        "hard_violation_count": len(violations),
    }
    return {
        "schema": SCHEMA,
        "task_id": task["id"],
        "prompt_id": task["prompt_id"],
        "family": task["family"],
        "seeds": seed_list,
        "seed_replicates": count,
        "matched_seeds": True,
        "threshold": threshold,
        "passed": not reasons,
        "reasons": list(reasons),
        "pass_reasons": list(reasons),
        "mean_normalized": mean_normalized,
        "ci95": ci95,
        "bootstrap": {"resamples": 1000, "fixed_rng_seed": 20240505, "ci95": ci95},
        "metrics": metrics,
        "violations": violations,
        "baseline_issues": baseline_issues,
        "per_seed": rows,
        "domain_warning": WARNING,
    }
