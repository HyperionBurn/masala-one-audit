"""Behavioural descriptors, probe batteries, and ontology-recovery validation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import masala_inventive_baselines as baselines
import masala_inventive_tasks_v2 as tasks

BD_SCHEMA = "masala-v05-bd-v1"
DEFAULT_THRESHOLD = 0.18


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def build_probe_battery(family: str, seed: int, n_states: int = 256) -> list[dict]:
    """Build deterministic canonical mid-episode observations for one family.

    States are rolled from task-v2 validation episodes using a fixed mix of the
    ontology policies. "Diverse" is operationalized as high disagreement among
    those ontology policies, with deterministic ties, rather than as arbitrary
    states that mostly invite idling.
    """
    if family not in tasks.FAMILIES:
        raise ValueError("unknown family")
    if not isinstance(n_states, int) or n_states <= 0:
        raise ValueError("n_states must be positive")
    task_list = tasks.generate_tasks(seed, 6, "validation", families=[family])
    policies = baselines.compile_ontology(family)
    ordered_policies = sorted(policies.items())
    seed_slice = tasks.evaluation_seeds(seed, "validation")
    records = []
    seen = set()
    for task_index, task in enumerate(task_list):
        for policy_index, (_, policy) in enumerate(ordered_policies):
            for replicate in range(4):
                eval_seed = seed_slice[(task_index + policy_index + replicate) % len(seed_slice)]
                observations = []
                tasks.run_episode(task, eval_seed, policy, observer=observations.append)
                for obs in observations:
                    if obs["step"] <= 0:
                        continue
                    key = _canonical(obs)
                    if key not in seen:
                        seen.add(key)
                        records.append(obs)
    if len(records) < n_states:
        for task in task_list:
            observations = []
            tasks.run_episode(task, seed_slice[0], ordered_policies[0][1], observer=observations.append)
            for obs in observations:
                key = _canonical(obs)
                if key not in seen:
                    seen.add(key)
                    records.append(obs)

    inactive = {"deadline_queue": ("idle",), "perishable_inventory": ("idle",), "local_routing": ("hold",)}[family]
    decorated = []
    for obs in records:
        features = []
        for _, policy in ordered_policies:
            try:
                action = policy(copy.deepcopy(obs))
                feature = decision_feature(family, obs, action) if valid_action(family, obs, action) else "error"
            except Exception:
                feature = "error"
            features.append(feature)
        spread = len(set(features))
        active = sum(1 for feature in features if feature != inactive)
        state = obs["state"]
        width = len(state.get("jobs", state.get("lots", state.get("queue", []))))
        decorated.append((spread, active, width, _canonical(obs), obs))
    decorated.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    if len(decorated) < n_states:
        raise RuntimeError(f"could not build {n_states} distinct probe states for {family}")
    return copy.deepcopy([item[4] for item in decorated[:n_states]])


def write_probe_fixture(path, family: str, seed: int) -> str:
    """Write a probe battery as JSON plus its canonical sha256; return the hash."""
    probes = build_probe_battery(family, seed)
    digest = hashlib.sha256(_canonical(probes).encode("utf-8")).hexdigest()
    payload = {"schema": BD_SCHEMA, "family": family, "seed": seed, "sha256": digest, "probes": probes}
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")
    return digest


def _bucket(rank: int, count: int) -> int:
    if count <= 1:
        return 0
    return min(3, int(rank * 4 / count))


def _rank(items: list, chosen, key) -> int:
    ordered = sorted((key(item), index) for index, item in enumerate(items))
    chosen_key = key(chosen)
    keys = []
    for value, _ in ordered:
        if value not in keys:
            keys.append(value)
    return keys.index(chosen_key)


def _exact(action: dict, fields: set[str]) -> bool:
    return isinstance(action, dict) and set(action) == fields


def _valid_deadline(obs: dict, action: dict) -> bool:
    if _exact(action, {"action"}) and action.get("action") == "idle":
        return True
    if not _exact(action, {"action", "job_id"}) or action.get("action") != "run":
        return False
    job = next((item for item in obs["state"]["jobs"] if item["id"] == action.get("job_id")), None)
    return job is not None and obs["state"]["time"] + job["duration"] <= job["deadline"]


def _valid_inventory(obs: dict, action: dict) -> bool:
    if _exact(action, {"action"}) and action.get("action") == "idle":
        return True
    if not _exact(action, {"action", "lot_id", "channel_id", "qty"}) or action.get("action") != "allocate":
        return False
    lot = next((item for item in obs["state"]["lots"] if item["id"] == action.get("lot_id")), None)
    channel = next((item for item in obs["state"]["channels"] if item["id"] == action.get("channel_id")), None)
    qty = action.get("qty")
    return (lot is not None and channel is not None and isinstance(qty, int) and not isinstance(qty, bool)
            and qty > 0 and not lot["expired"] and qty <= lot["qty"] and qty <= channel["demand"])


def _valid_routing(obs: dict, action: dict) -> bool:
    if _exact(action, {"action"}) and action.get("action") == "hold":
        return True
    if not _exact(action, {"action", "packet_id", "neighbor"}) or action.get("action") != "send":
        return False
    packet = next((item for item in obs["state"]["queue"] if item["id"] == action.get("packet_id")), None)
    neighbor = next((item for item in obs["state"]["neighbors"] if item["id"] == action.get("neighbor")), None)
    return packet is not None and neighbor is not None and neighbor["queue_load"] < neighbor["capacity"]


def valid_action(family: str, obs: dict, action) -> bool:
    if not isinstance(action, dict):
        return False
    if family == "deadline_queue":
        return _valid_deadline(obs, action)
    if family == "perishable_inventory":
        return _valid_inventory(obs, action)
    if family == "local_routing":
        return _valid_routing(obs, action)
    raise ValueError("unknown family")


def decision_feature(family: str, obs: dict, action: dict):
    """Return the discrete behavioural feature for a valid decision."""
    state = obs["state"]
    if family == "deadline_queue":
        if action.get("action") == "idle":
            return ("idle",)
        job = next((item for item in state["jobs"] if item["id"] == action.get("job_id")), None)
        if job is None:
            return ("invalid",)
        jobs = state["jobs"]
        deadline_rank = _rank(jobs, job, lambda item: (item["deadline"], item["id"]))
        density_rank = _rank(jobs, job, lambda item: (-item["value"] / item["duration"], item["id"]))
        return ("run", _bucket(deadline_rank, len(jobs)), _bucket(density_rank, len(jobs)))
    if family == "perishable_inventory":
        if action.get("action") == "idle":
            return ("idle",)
        lot = next((item for item in state["lots"] if item["id"] == action.get("lot_id")), None)
        channel = next((item for item in state["channels"] if item["id"] == action.get("channel_id")), None)
        if lot is None or channel is None:
            return ("invalid",)
        lots = state["lots"]
        channels = state["channels"]
        expiry_rank = _rank(lots, lot, lambda item: (item["expires_in"], item["id"]))
        price_rank = _rank(channels, channel, lambda item: (-item["price"], item["id"]))
        qty = action.get("qty", 0)
        qty_bucket = 0 if qty <= 1 else 1 if qty <= 3 else 2 if qty <= 6 else 3
        return ("allocate", _bucket(expiry_rank, len(lots)), _bucket(price_rank, len(channels)), qty_bucket)
    if family == "local_routing":
        if action.get("action") == "hold":
            return ("hold",)
        packet = next((item for item in state["queue"] if item["id"] == action.get("packet_id")), None)
        neighbor = next((item for item in state["neighbors"] if item["id"] == action.get("neighbor")), None)
        if packet is None or neighbor is None:
            return ("invalid",)
        neighbors = state["neighbors"]
        queue = state["queue"]
        load_rank = _rank(neighbors, neighbor, lambda item: (item["queue_load"], item["id"]))
        priority_rank = _rank(queue, packet, lambda item: (-item["priority"], item["id"]))
        ttl_rank = _rank(queue, packet, lambda item: (item["ttl"], item["id"]))
        return ("send", _bucket(load_rank, len(neighbors)), neighbor["id"] == packet["dest"],
                _bucket(priority_rank, len(queue)), _bucket(ttl_rank, len(queue)))
    raise ValueError("unknown family")


def descriptor(family: str, policy_callable, probes: list[dict]) -> dict:
    """Normalized decision-feature histogram; errors and invalid actions count as error."""
    counts = {}
    total = 0
    for probe in probes:
        try:
            action = policy_callable(copy.deepcopy(probe))
            if not valid_action(family, probe, action):
                feature = "error"
            else:
                feature = decision_feature(family, probe, action)
        except Exception:
            feature = "error"
        counts[feature] = counts.get(feature, 0) + 1
        total += 1
    if total == 0:
        return {}
    return {feature: count / total for feature, count in sorted(counts.items(), key=lambda pair: str(pair[0]))}


def bd_distance(a: dict, b: dict) -> float:
    """Half-L1 histogram distance in [0, 1]."""
    keys = set(a) | set(b)
    return min(1.0, 0.5 * sum(abs(a.get(key, 0.0) - b.get(key, 0.0)) for key in keys))


def _average_linkage(descriptors: list[dict], left: list[int], right: list[int]) -> float:
    total = 0.0
    for i in left:
        for j in right:
            total += bd_distance(descriptors[i], descriptors[j])
    return total / (len(left) * len(right))


def cluster(descriptors: list[dict], threshold: float) -> list[int]:
    """Deterministic average-linkage agglomerative clustering."""
    clusters = [[index] for index in range(len(descriptors))]
    while len(clusters) > 1:
        best = None
        for left_index in range(len(clusters)):
            for right_index in range(left_index + 1, len(clusters)):
                distance = _average_linkage(descriptors, clusters[left_index], clusters[right_index])
                key = (distance, tuple(clusters[left_index]), tuple(clusters[right_index]))
                if best is None or key < best[0]:
                    best = (key, left_index, right_index)
        if best is None or best[0][0] > threshold:
            break
        _, left_index, right_index = best
        clusters[left_index] = sorted(clusters[left_index] + clusters[right_index])
        del clusters[right_index]
    ordered = sorted((min(cluster), sorted(cluster)) for cluster in clusters)
    labels = [0] * len(descriptors)
    for label, (_, members) in enumerate(ordered):
        for index in members:
            labels[index] = label
    return labels


def adjusted_rand_index(true: list, pred: list) -> float:
    """Adjusted Rand index, stdlib implementation."""
    if len(true) != len(pred):
        raise ValueError("label lengths differ")
    n = len(true)
    if n < 2:
        return 1.0
    contingency = {}
    true_counts = {}
    pred_counts = {}
    for left, right in zip(true, pred):
        contingency[(left, right)] = contingency.get((left, right), 0) + 1
        true_counts[left] = true_counts.get(left, 0) + 1
        pred_counts[right] = pred_counts.get(right, 0) + 1

    def comb2(value):
        return value * (value - 1) / 2

    sum_pairs = sum(comb2(value) for value in contingency.values())
    sum_true = sum(comb2(value) for value in true_counts.values())
    sum_pred = sum(comb2(value) for value in pred_counts.values())
    total = comb2(n)
    if total == 0:
        return 1.0
    expected = sum_true * sum_pred / total
    maximum = (sum_true + sum_pred) / 2
    denominator = maximum - expected
    if denominator == 0:
        return 1.0 if sum_pairs == maximum else 0.0
    return (sum_pairs - expected) / denominator


_RECOVERY_CACHE = {}


def _recovery_data(family: str, seed: int, n_variants: int = 2) -> dict:
    key = (family, seed, n_variants)
    if key in _RECOVERY_CACHE:
        return _RECOVERY_CACHE[key]
    probes = build_probe_battery(family, seed)
    items = []
    true_labels = []
    descs = []
    for name, source in sorted(baselines.ONTOLOGY[family].items()):
        variants = [source]
        if family == "deadline_queue" and name == "edf":
            variants.append(baselines.STRONG_BASELINES[family]["edf_value_tiebreak"])
        variants.extend(baselines.perturbed_variants(family, name, n_variants, seed))
        for variant_index, variant_source in enumerate(variants):
            policy = baselines.Policy(variant_source)
            items.append(f"{name}#{variant_index}")
            true_labels.append(name)
            descs.append(descriptor(family, policy, probes))
    data = {
        "family": family,
        "items": items,
        "true_labels": true_labels,
        "descriptors": descs,
        "probe_count": len(probes),
    }
    _RECOVERY_CACHE[key] = data
    return data


def _recovery_one_family(family: str, seed: int, threshold: float, n_variants: int = 2) -> dict:
    data = _recovery_data(family, seed, n_variants)
    pred = cluster(data["descriptors"], threshold)
    return {
        "family": family,
        "ari": adjusted_rand_index(data["true_labels"], pred),
        "items": data["items"],
        "true_labels": data["true_labels"],
        "pred_labels": pred,
        "descriptors": data["descriptors"],
        "probe_count": data["probe_count"],
    }


def ontology_recovery(family_list, seed: int, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Cluster ontology policies and numeric perturbations; true label is strategy name."""
    families = [family_list] if isinstance(family_list, str) else list(family_list)
    reports = [_recovery_one_family(family, seed, threshold) for family in families]
    flat_labels = []
    items = []
    true_labels = []
    offset = 0
    for report in reports:
        items.extend(f"{report['family']}/{item}" for item in report["items"])
        true_labels.extend(f"{report['family']}/{label}" for label in report["true_labels"])
        flat_labels.extend(label + offset for label in report["pred_labels"])
        offset = max(flat_labels) + 1 if flat_labels else 0
    mean_ari = sum(report["ari"] for report in reports) / len(reports)
    return {
        "ari": mean_ari,
        "labels": flat_labels,
        "report": {
            "seed": seed,
            "threshold": threshold,
            "items": items,
            "true_labels": true_labels,
            "per_family": {report["family"]: {key: report[key] for key in ("ari", "items", "true_labels", "pred_labels", "probe_count")} for report in reports},
        },
    }


def ontology_validation(cal_seeds=(1, 2, 3), val_seeds=(4, 5, 6, 7, 8), thresholds=None) -> dict:
    """Calibrate one BD clustering threshold, then validate it on frozen seeds.

    Calibration maximizes the mean ARI over all families and calibration seeds;
    exact ties keep the smaller threshold. Validation seeds are never consulted
    during threshold selection.
    """
    cal = [int(seed) for seed in cal_seeds]
    val = [int(seed) for seed in val_seeds]
    if not cal or not val or set(cal) & set(val):
        raise ValueError("calibration and validation seeds must be non-empty and disjoint")
    if thresholds is None:
        thresholds = [0.0, 0.02, 0.05, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2, 0.25, 0.3, 0.4]
    grid = sorted(float(threshold) for threshold in thresholds)
    if not grid:
        raise ValueError("threshold grid must be non-empty")

    best_threshold = None
    best_score = None
    calibration_scores = {}
    for threshold in grid:
        values = []
        for seed in cal:
            for family in tasks.FAMILIES:
                values.append(_recovery_one_family(family, seed, threshold)["ari"])
        score = sum(values) / len(values)
        calibration_scores[threshold] = score
        if best_score is None or score > best_score:
            best_threshold = threshold
            best_score = score

    per_seed = {}
    probe_counts = {}
    family_values = {family: [] for family in tasks.FAMILIES}
    for family in tasks.FAMILIES:
        per_seed[family] = {}
        probe_counts[family] = {}
        for seed in val:
            recovery = _recovery_one_family(family, seed, best_threshold)
            ari = recovery["ari"]
            per_seed[family][seed] = ari
            probe_counts[family][seed] = recovery["probe_count"]
            family_values[family].append(ari)
    per_family_mean = {
        family: sum(values) / len(values)
        for family, values in family_values.items()
    }
    all_values = [value for values in family_values.values() for value in values]
    return {
        "threshold": best_threshold,
        "per_family_mean": per_family_mean,
        "per_seed": per_seed,
        "passed": all(value >= 0.7 for value in per_family_mean.values()),
        "min_validation_ari": min(all_values),
        "calibration_mean_ari": calibration_scores,
        "probe_counts": probe_counts,
    }


def threshold_sensitivity(family_list, seed: int, thresholds=None) -> list[tuple[float, float]]:
    """Return (threshold, ontology-recovery ARI) over a deterministic grid."""
    if thresholds is None:
        thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
    return [(float(threshold), ontology_recovery(family_list, seed, float(threshold))["ari"]) for threshold in thresholds]
