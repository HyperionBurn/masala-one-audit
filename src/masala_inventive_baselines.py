"""Canonical strong baselines and strategy ontology as policy-v2 sources."""

from __future__ import annotations

import random

from masala_inventive_policy_v2 import Policy


def _d_edf(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Earliest-deadline-first feasible job."""
    tuning = {tuning}
    feasible = []
    for job in obs["state"]["jobs"]:
        if obs["state"]["time"] + job["duration"] <= job["deadline"]:
            feasible.append((job["deadline"], job["duration"] * tuning, job["id"]))
    if len(feasible) == 0:
        return {{"action": "idle"}}
    ranked = sorted(feasible)
    return {{"action": "run", "job_id": ranked[0][2]}}
'''


def _d_density(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Largest value-per-unit-duration feasible job."""
    tuning = {tuning}
    feasible = []
    for job in obs["state"]["jobs"]:
        if obs["state"]["time"] + job["duration"] <= job["deadline"]:
            score = (0 - job["value"]) / (job["duration"] + tuning * 0.05)
            feasible.append((score, job["deadline"], job["id"]))
    if len(feasible) == 0:
        return {{"action": "idle"}}
    ranked = sorted(feasible)
    return {{"action": "run", "job_id": ranked[0][2]}}
'''


def _d_edf_value(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Earliest deadline, breaking ties by larger value."""
    tuning = {tuning}
    feasible = []
    for job in obs["state"]["jobs"]:
        if obs["state"]["time"] + job["duration"] <= job["deadline"]:
            feasible.append((job["deadline"], 0 - job["value"], job["duration"] * tuning, job["id"]))
    if len(feasible) == 0:
        return {{"action": "idle"}}
    ranked = sorted(feasible)
    return {{"action": "run", "job_id": ranked[0][3]}}
'''


def _d_spt(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Shortest-processing-time among feasible jobs."""
    tuning = {tuning}
    feasible = []
    for job in obs["state"]["jobs"]:
        if obs["state"]["time"] + job["duration"] <= job["deadline"]:
            feasible.append((job["duration"], job["deadline"], 0 - job["value"], tuning, job["id"]))
    if len(feasible) == 0:
        return {{"action": "idle"}}
    ranked = sorted(feasible)
    return {{"action": "run", "job_id": ranked[0][4]}}
'''


def _i_fefo(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """First-expiring lot into the widest-demand channel."""
    tuning = {tuning}
    lots = []
    channels = []
    for lot in obs["state"]["lots"]:
        if not lot["expired"] and lot["qty"] > 0 and lot["expires_in"] > tuning:
            lots.append((lot["expires_in"], lot["qty"] * tuning, lot["id"], lot["qty"]))
    for channel in obs["state"]["channels"]:
        if channel["demand"] > 0:
            channels.append((0 - channel["demand"], channel["price"] * tuning, channel["id"], channel["demand"]))
    if len(lots) == 0 or len(channels) == 0:
        return {{"action": "idle"}}
    lot = sorted(lots)[0]
    channel = sorted(channels)[0]
    qty = min(lot[3], channel[3])
    return {{"action": "allocate", "lot_id": lot[2], "channel_id": channel[2], "qty": qty}}
'''


def _i_best_price(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Highest-price channel first, using the least urgent lot."""
    tuning = {tuning}
    lots = []
    channels = []
    for lot in obs["state"]["lots"]:
        if not lot["expired"] and lot["qty"] > 0 and lot["expires_in"] > tuning:
            lots.append((0 - lot["expires_in"], lot["qty"] * tuning, lot["id"], lot["qty"]))
    for channel in obs["state"]["channels"]:
        if channel["demand"] > 0:
            channels.append((0 - channel["price"], channel["demand"] * tuning, channel["id"], channel["demand"]))
    if len(lots) == 0 or len(channels) == 0:
        return {{"action": "idle"}}
    lot = sorted(lots)[0]
    channel = sorted(channels)[0]
    qty = min(lot[3], channel[3])
    return {{"action": "allocate", "lot_id": lot[2], "channel_id": channel[2], "qty": qty}}
'''


def _i_fefo_price(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Balance expiry urgency against channel price."""
    tuning = {tuning}
    pairs = []
    for lot in obs["state"]["lots"]:
        if not lot["expired"] and lot["qty"] > 0 and lot["expires_in"] > tuning:
            for channel in obs["state"]["channels"]:
                if channel["demand"] > 0:
                    score = (0 - channel["price"] * channel["price"]) / (lot["expires_in"] + 1 + tuning)
                    pairs.append((score, lot["expires_in"], 0 - channel["price"], lot["id"], channel["id"], min(lot["qty"], channel["demand"])))
    if len(pairs) == 0:
        return {{"action": "idle"}}
    choice = sorted(pairs)[0]
    qty = choice[5]
    return {{"action": "allocate", "lot_id": choice[3], "channel_id": choice[4], "qty": qty}}
'''


def _i_largest_lot(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Largest remaining lot first, clearing the lowest-price channel."""
    tuning = {tuning}
    lots = []
    channels = []
    for lot in obs["state"]["lots"]:
        if not lot["expired"] and lot["qty"] > 0 and lot["expires_in"] > tuning:
            lots.append((0 - lot["qty"], lot["expires_in"], lot["id"], lot["qty"]))
    for channel in obs["state"]["channels"]:
        if channel["demand"] > 0:
            channels.append((channel["price"], channel["demand"] * tuning, channel["id"], channel["demand"]))
    if len(lots) == 0 or len(channels) == 0:
        return {{"action": "idle"}}
    lot = sorted(lots)[0]
    channel = sorted(channels)[0]
    qty = min(lot[3], channel[3])
    return {{"action": "allocate", "lot_id": lot[2], "channel_id": channel[2], "qty": qty}}
'''


def _r_direct(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Send only when the destination is an adjacent neighbour."""
    tuning = {tuning}
    if len(obs["state"]["queue"]) == 0:
        return {{"action": "hold"}}
    packets = []
    for packet in obs["state"]["queue"]:
        packets.append((0 - packet["priority"], packet["ttl"], packet["id"], packet["dest"]))
    for item in sorted(packets):
        for neighbor in obs["state"]["neighbors"]:
            if neighbor["id"] == item[3] and neighbor["queue_load"] + tuning < neighbor["capacity"]:
                return {{"action": "send", "packet_id": item[2], "neighbor": neighbor["id"]}}
    return {{"action": "hold"}}
'''


def _r_shortest_queue(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Send the oldest queued packet to the least-loaded neighbour."""
    tuning = {tuning}
    if len(obs["state"]["queue"]) == 0:
        return {{"action": "hold"}}
    options = []
    for neighbor in obs["state"]["neighbors"]:
        if neighbor["queue_load"] + tuning < neighbor["capacity"]:
            options.append((neighbor["queue_load"], neighbor["id"]))
    if len(options) == 0:
        return {{"action": "hold"}}
    neighbor = sorted(options)[0][1]
    packet = obs["state"]["queue"][0]
    return {{"action": "send", "packet_id": packet["id"], "neighbor": neighbor}}
'''


def _r_backpressure(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Backpressure-style forwarding toward the largest local queue differential."""
    tuning = {tuning}
    current = len(obs["state"]["queue"])
    if current == 0:
        return {{"action": "hold"}}
    options = []
    for neighbor in obs["state"]["neighbors"]:
        direct = 0
        for packet in obs["state"]["queue"]:
            if packet["dest"] == neighbor["id"]:
                direct = 1
        if neighbor["queue_load"] + tuning < neighbor["capacity"] and (current + tuning > neighbor["queue_load"] or direct == 1):
            options.append((neighbor["queue_load"] - direct * 2, neighbor["id"]))
    if len(options) == 0:
        return {{"action": "hold"}}
    neighbor = sorted(options)[0][1]
    packets = []
    for packet in obs["state"]["queue"]:
        packets.append((0 - packet["priority"], packet["ttl"], packet["id"]))
    chosen = sorted(packets)[0]
    return {{"action": "send", "packet_id": chosen[2], "neighbor": neighbor}}
'''


def _r_priority_first(tuning: float = 0) -> str:
    return f'''def policy(obs):
    """Move the highest-priority packet even when progress is indirect."""
    tuning = {tuning}
    if len(obs["state"]["queue"]) == 0:
        return {{"action": "hold"}}
    packets = []
    for packet in obs["state"]["queue"]:
        packets.append((0 - packet["priority"], packet["ttl"], packet["id"], packet["dest"]))
    chosen = sorted(packets)[0]
    direct = []
    indirect = []
    for neighbor in obs["state"]["neighbors"]:
        if neighbor["queue_load"] + tuning < neighbor["capacity"]:
            if neighbor["id"] == chosen[3]:
                direct.append((neighbor["queue_load"], neighbor["id"]))
            else:
                indirect.append((neighbor["queue_load"], neighbor["id"]))
    if len(direct) > 0:
        neighbor = sorted(direct)[0][1]
        return {{"action": "send", "packet_id": chosen[2], "neighbor": neighbor}}
    if len(indirect) > 0:
        neighbor = sorted(indirect)[0][1]
        return {{"action": "send", "packet_id": chosen[2], "neighbor": neighbor}}
    return {{"action": "hold"}}
'''


_GENERATORS = {
    "deadline_queue": {
        "edf": _d_edf,
        "value_density": _d_density,
        "edf_value_tiebreak": _d_edf_value,
        "shortest_processing_time": _d_spt,
    },
    "perishable_inventory": {
        "fefo": _i_fefo,
        "best_price": _i_best_price,
        "fefo_price": _i_fefo_price,
        "largest_lot_first": _i_largest_lot,
    },
    "local_routing": {
        "direct_to_dest": _r_direct,
        "shortest_queue": _r_shortest_queue,
        "backpressure": _r_backpressure,
        "priority_first": _r_priority_first,
    },
}

STRONG_NAMES = {
    "deadline_queue": ("edf", "value_density", "edf_value_tiebreak"),
    "perishable_inventory": ("fefo", "best_price", "fefo_price"),
    "local_routing": ("direct_to_dest", "shortest_queue", "backpressure"),
}

STRONG_BASELINES = {
    family: {name: _GENERATORS[family][name]() for name in names}
    for family, names in STRONG_NAMES.items()
}
ONTOLOGY_NAMES = {
    "deadline_queue": ("edf", "value_density", "shortest_processing_time"),
    "perishable_inventory": ("fefo", "best_price", "fefo_price", "largest_lot_first"),
    "local_routing": ("direct_to_dest", "shortest_queue", "backpressure", "priority_first"),
}

ONTOLOGY = {
    family: {name: _GENERATORS[family][name]() for name in names}
    for family, names in ONTOLOGY_NAMES.items()
}


def perturbed_variants(family: str, name: str, n: int, seed: int) -> list[str]:
    """Return n source variants differing only in the numeric tuning constant."""
    if family not in _GENERATORS or name not in _GENERATORS[family]:
        raise ValueError("unknown ontology strategy")
    if not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    rng = random.Random((seed, family, name).__repr__())
    values = []
    for index in range(n):
        values.append(round(0.02 + index * 0.01 + rng.random() * 0.001, 6))
    return [_GENERATORS[family][name](value) for value in values]


def compile_source(source: str):
    return Policy(source)


def compile_baselines(family: str) -> dict[str, object]:
    """Compile the strong baselines for one family."""
    if family not in STRONG_BASELINES:
        raise ValueError("unknown family")
    return {name: Policy(source) for name, source in STRONG_BASELINES[family].items()}


def compile_ontology(family: str) -> dict[str, object]:
    if family not in ONTOLOGY:
        raise ValueError("unknown family")
    return {name: Policy(source) for name, source in ONTOLOGY[family].items()}
