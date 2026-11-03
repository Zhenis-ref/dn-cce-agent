import warnings
warnings.filterwarnings("ignore")

import numpy as np


RHO_SOFT = 0.80
RHO_ACT_THRESHOLD = 0.80

H1 = 1
H12 = 12
CCE_BUDGET = 18
ENERGY_BUDGET = 8
TOPOLOGY_BUDGET = 10
EPS = 1e-9


def get_max_rho(obs):
    return float(np.max(np.asarray(obs.rho, dtype=float)))


def safe_cv(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0
    return float(np.std(values) / (np.mean(values) + EPS))


# =============================================================================
# REAL TOPOLOGICAL GRAPH: 540 TOPOLOGICAL OBJECTS / BUSES
#
# IMPORTANT:
# This does NOT use line_or_to_subid / line_ex_to_subid as graph nodes.
# It uses Grid2Op's native connectivity_matrix(), which incorporates topo_vect.
# =============================================================================

def real_connectivity_matrix(obs):
    matrix = np.asarray(obs.connectivity_matrix(), dtype=np.uint8)
    matrix = np.maximum(matrix, matrix.T)
    np.fill_diagonal(matrix, 0)
    return matrix


def adjacency_from_matrix(matrix):
    return [set(np.flatnonzero(matrix[i])) for i in range(matrix.shape[0])]


def connected_components(adjacency):
    n = len(adjacency)
    visited = np.zeros(n, dtype=bool)
    components = []

    for root in range(n):
        if visited[root]:
            continue

        stack = [root]
        visited[root] = True
        component = []

        while stack:
            node = stack.pop()
            component.append(node)

            for neighbor in adjacency[node]:
                if not visited[neighbor]:
                    visited[neighbor] = True
                    stack.append(neighbor)

        components.append(component)

    return components


def bridge_edges(adjacency):
    """
    Tarjan bridge algorithm on the actual 540-node connectivity graph.
    Returns pairs of topological-node indices.
    """
    n = len(adjacency)
    tin = np.full(n, -1, dtype=int)
    low = np.full(n, -1, dtype=int)
    parent = np.full(n, -1, dtype=int)

    timer = 0
    bridges = []

    def dfs(node):
        nonlocal timer

        tin[node] = timer
        low[node] = timer
        timer += 1

        for neighbor in adjacency[node]:
            if neighbor == parent[node]:
                continue

            if tin[neighbor] != -1:
                low[node] = min(low[node], tin[neighbor])
            else:
                parent[neighbor] = node
                dfs(neighbor)

                low[node] = min(low[node], low[neighbor])

                if low[neighbor] > tin[node]:
                    bridges.append((node, neighbor))

    for node in range(n):
        if tin[node] == -1:
            dfs(node)

    return bridges


def line_endpoint_topological_nodes(obs):
    """
    Maps each physical line to its CURRENT topological endpoint positions.

    Grid2Op exposes these position arrays precisely for topo_vect / connectivity
    representation. A disconnected endpoint is represented by topo_vect <= 0.
    """
    or_pos = np.asarray(obs.line_or_pos_topo_vect, dtype=int)
    ex_pos = np.asarray(obs.line_ex_pos_topo_vect, dtype=int)
    topo = np.asarray(obs.topo_vect, dtype=int)

    endpoints = []

    for line_id in range(len(obs.rho)):
        u = int(or_pos[line_id])
        v = int(ex_pos[line_id])

        active = (
            0 <= u < topo.size
            and 0 <= v < topo.size
            and topo[u] > 0
            and topo[v] > 0
            and bool(obs.line_status[line_id])
        )

        endpoints.append((u, v, active))

    return endpoints


def real_topology_risk(obs):
    """
    ΔD structural topology terms from actual bus-level graph.

    D_island:
      measures fragmentation of the actual 540-node connectivity graph.

    D_cut:
      measures how many real graph bridges are physically stressed.
      A bridge itself is a topological connection; stress is projected from
      physical lines whose active endpoints coincide with the bridge endpoints.
    """
    matrix = real_connectivity_matrix(obs)
    adjacency = adjacency_from_matrix(matrix)
    components = connected_components(adjacency)
    bridges = bridge_edges(adjacency)

    n_nodes = len(adjacency)
    n_components = len(components)
    largest_component = max((len(component) for component in components), default=0)

    # Fragmentation / islanding on the actual bus graph.
    component_fraction = (n_components - 1) / max(n_nodes - 1, 1)
    detached_fraction = 1.0 - largest_component / max(n_nodes, 1)

    d_island = float(np.clip(
        0.50 * component_fraction + 0.50 * detached_fraction,
        0.0,
        1.0
    ))

    # Build physical stress projection onto actual graph edges.
    rho = np.asarray(obs.rho, dtype=float)
    edge_stress = {}

    for line_id, (u, v, active) in enumerate(line_endpoint_topological_nodes(obs)):
        if not active:
            continue

        key = (min(u, v), max(u, v))
        edge_stress[key] = max(edge_stress.get(key, 0.0), float(rho[line_id]))

    bridge_stresses = []

    for u, v in bridges:
        key = (min(u, v), max(u, v))
        bridge_stresses.append(edge_stress.get(key, 0.0))

    bridge_stresses = np.asarray(bridge_stresses, dtype=float)

    if bridge_stresses.size == 0:
        d_cut = 0.0
        stressed_bridge_fraction = 0.0
        max_bridge_rho = 0.0
    else:
        excess = np.maximum(0.0, bridge_stresses - RHO_SOFT)
        d_cut = float(np.mean(excess / max(1.0 - RHO_SOFT, EPS)))
        stressed_bridge_fraction = float(np.mean(bridge_stresses > RHO_SOFT))
        max_bridge_rho = float(np.max(bridge_stresses))

    disconnected_topo_fraction = float(np.mean(np.asarray(obs.topo_vect) <= 0))

    topology_score = float(np.clip(
        0.45 * d_cut
        + 0.35 * d_island
        + 0.10 * stressed_bridge_fraction
        + 0.10 * disconnected_topo_fraction,
        0.0,
        1.0
    ))

    return topology_score, {
        "topo": topology_score,
        "d_cut": d_cut,
        "d_island": d_island,
        "bridge_count": int(len(bridges)),
        "stressed_bridge_fraction": stressed_bridge_fraction,
        "max_bridge_rho": max_bridge_rho,
        "n_components": int(n_components),
        "largest_component": int(largest_component),
        "disconnected_topo_fraction": disconnected_topo_fraction,
    }


# =============================================================================
# ΔN / ΔD
# =============================================================================

def substation_stress_distribution(obs):
    """
    This remains a substation-level aggregate only for load heterogeneity.
    It is NOT used as the topology graph.
    """
    n_sub = int(obs.n_sub)
    values = np.zeros(n_sub, dtype=float)
    counts = np.zeros(n_sub, dtype=float)

    rho = np.asarray(obs.rho, dtype=float)
    line_or = np.asarray(obs.line_or_to_subid, dtype=int)
    line_ex = np.asarray(obs.line_ex_to_subid, dtype=int)

    for line_id, value in enumerate(rho):
        for sub in (line_or[line_id], line_ex[line_id]):
            if 0 <= sub < n_sub:
                values[sub] += value
                counts[sub] += 1.0

    return values / np.maximum(counts, 1.0)


def concentration(values):
    values = np.maximum(np.asarray(values, dtype=float), 0.0)

    if values.size <= 1:
        return 0.0

    total = float(np.sum(values))

    if total <= EPS:
        return 0.0

    p = values / total
    entropy = -float(np.sum(p * np.log(p + EPS)))
    maximum_entropy = np.log(values.size)

    return float(np.clip(1.0 - entropy / (maximum_entropy + EPS), 0.0, 1.0))


def compute_delta_n(obs, previous_obs=None):
    rho = np.asarray(obs.rho, dtype=float)

    peak_rho = get_max_rho(obs)
    overload_mass = float(np.mean(np.maximum(0.0, rho - RHO_SOFT)))

    if previous_obs is None:
        load_change = 0.0
        gen_change = 0.0
    else:
        load_now = float(np.sum(obs.load_p))
        load_prev = float(np.sum(previous_obs.load_p))

        gen_now = float(np.sum(obs.gen_p))
        gen_prev = float(np.sum(previous_obs.gen_p))

        load_change = abs(load_now - load_prev) / (abs(load_prev) + EPS)
        gen_change = abs(gen_now - gen_prev) / (abs(gen_prev) + EPS)

    delta_n = (
        0.55 * peak_rho
        + 0.25 * overload_mass
        + 0.10 * load_change
        + 0.10 * gen_change
    )

    return float(delta_n)


def compute_delta_d(obs):
    rho = np.asarray(obs.rho, dtype=float)

    rho_cv = safe_cv(rho)
    sub_concentration = concentration(substation_stress_distribution(obs))

    topology_score, topo_info = real_topology_risk(obs)

    if hasattr(obs, "storage_charge") and hasattr(obs, "storage_Emax"):
        charge = np.asarray(obs.storage_charge, dtype=float)
        emax = np.asarray(obs.storage_Emax, dtype=float)

        if charge.size > 0:
            storage_cv = safe_cv(charge / np.maximum(emax, EPS))
        else:
            storage_cv = 0.0
    else:
        storage_cv = 0.0

    delta_d = (
        0.20 * rho_cv
        + 0.15 * sub_concentration
        + 0.55 * topology_score
        + 0.10 * storage_cv
    )

    return float(delta_d), {
        "rho_cv": rho_cv,
        "sub_concentration": sub_concentration,
        "storage_cv": storage_cv,
        **topo_info,
    }


def structural_score(obs, previous_obs=None):
    dn = compute_delta_n(obs, previous_obs)
    dd, dd_info = compute_delta_d(obs)

    score = dn * (1.0 + dd)

    return float(score), dn, dd, dd_info


# =============================================================================
# CANDIDATE GENERATION
# =============================================================================

def available_down(obs, generator_id):
    return max(
        0.0,
        min(
            float(obs.gen_p[generator_id] - obs.gen_pmin[generator_id]),
            float(obs.gen_max_ramp_down[generator_id]),
        ),
    )


def available_up(obs, generator_id):
    return max(
        0.0,
        min(
            float(obs.gen_pmax[generator_id] - obs.gen_p[generator_id]),
            float(obs.gen_max_ramp_up[generator_id]),
        ),
    )


def make_storage_candidates(env, obs, budget):
    if budget <= 0 or int(env.n_storage) <= 0:
        return []

    charge = np.asarray(obs.storage_charge, dtype=float)
    emax = np.asarray(obs.storage_Emax, dtype=float)

    p_prod = np.asarray(env.storage_max_p_prod, dtype=float)
    p_absorb = np.asarray(env.storage_max_p_absorb, dtype=float)

    ids = list(range(int(env.n_storage)))
    ids.sort(
        key=lambda i: charge[i] / max(emax[i], EPS),
        reverse=True,
    )

    candidates = []

    for storage_id in ids:
        if charge[storage_id] > 0.5:
            command = np.zeros(int(env.n_storage), dtype=float)
            command[storage_id] = p_prod[storage_id]

            candidates.append({
                "kind": "storage",
                "label": f"storage {storage_id} DISCHARGE {p_prod[storage_id]:.1f} MW",
                "action": env.action_space({"set_storage": command}),
            })

            if len(candidates) >= budget:
                return candidates

    for storage_id in ids:
        if charge[storage_id] < emax[storage_id] - 0.5:
            command = np.zeros(int(env.n_storage), dtype=float)
            command[storage_id] = -p_absorb[storage_id]

            candidates.append({
                "kind": "storage",
                "label": f"storage {storage_id} CHARGE {p_absorb[storage_id]:.1f} MW",
                "action": env.action_space({"set_storage": command}),
            })

            if len(candidates) >= budget:
                return candidates

    return candidates


def make_redispatch_candidates(env, obs, budget):
    if budget <= 0:
        return []

    redispatchable = np.where(
        np.asarray(obs.gen_redispatchable, dtype=bool)
    )[0].tolist()

    down_ids = [
        gid for gid in redispatchable
        if available_down(obs, gid) > 1e-6
    ]

    up_ids = [
        gid for gid in redispatchable
        if available_up(obs, gid) > 1e-6
    ]

    down_ids.sort(key=lambda gid: available_down(obs, gid), reverse=True)
    up_ids.sort(key=lambda gid: available_up(obs, gid), reverse=True)

    candidates = []
    used = set()

    for down_id in down_ids:
        for up_id in up_ids:
            if down_id == up_id:
                continue

            if (down_id, up_id) in used:
                continue

            power = min(
                available_down(obs, down_id),
                available_up(obs, up_id),
            )

            if power <= 1e-6:
                continue

            redispatch = np.zeros(int(env.n_gen), dtype=float)
            redispatch[down_id] = -power
            redispatch[up_id] = power

            candidates.append({
                "kind": "redispatch",
                "label": f"g{down_id} DOWN / g{up_id} UP / {power:.3f} MW",
                "action": env.action_space({"redispatch": redispatch}),
            })

            used.add((down_id, up_id))

            if len(candidates) >= budget:
                return candidates

    return candidates




def substation_slice(obs, sub_id):
    """Return [start, end) slice of topo_vect belonging to one substation."""
    sub_info = np.asarray(obs.sub_info, dtype=int)
    start = int(np.sum(sub_info[:sub_id]))
    end = start + int(sub_info[sub_id])
    return start, end


def make_set_bus_action(env, sub_id, config):
    """
    Build a Grid2Op set_bus action for one substation.

    The first form is the standard Grid2Op dictionary format. The fallbacks are
    intentionally kept because Grid2Op versions differ slightly in how they
    accept numpy arrays vs python lists.
    """
    config_array = np.asarray(config, dtype=int)
    config_list = [int(x) for x in config_array.tolist()]

    attempts = [
        {"set_bus": {"substations_id": [(int(sub_id), config_array)]}},
        {"set_bus": {"substations_id": [(int(sub_id), config_list)]}},
    ]

    last_error = None
    for payload in attempts:
        try:
            return env.action_space(payload)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(f"cannot build set_bus action for sub {sub_id}: {last_error}")


def stressed_substations(obs, limit):
    """
    Select substations from the present physical stress field.

    This is not a hardcoded blacklist / whitelist. It derives candidate topology
    locations from the currently stressed lines and their endpoint substations.
    """
    rho = np.asarray(obs.rho, dtype=float)
    line_or = np.asarray(obs.line_or_to_subid, dtype=int)
    line_ex = np.asarray(obs.line_ex_to_subid, dtype=int)

    order = np.argsort(-rho)
    scores = {}

    for rank, line_id in enumerate(order[:max(1, 2 * limit + 4)]):
        weight = float(rho[line_id]) + 0.01 * (len(order) - rank)
        for sub in (int(line_or[line_id]), int(line_ex[line_id])):
            if 0 <= sub < int(obs.n_sub):
                scores[sub] = max(scores.get(sub, 0.0), weight)

    selected = sorted(scores, key=lambda sub: scores[sub], reverse=True)
    return selected[:limit]


def bus_configurations_for_substation(obs, sub_id, max_configs=4):
    """
    Generate compact, physically interpretable bus configurations for one sub.

    No manual rule is tied to a particular substation. The generator only flips
    bus assignment patterns inside the currently stressed substation.
    """
    start, end = substation_slice(obs, sub_id)
    current = np.asarray(obs.topo_vect[start:end], dtype=int)

    if current.size <= 0:
        return []

    # Disconnected objects cannot be commanded as bus -1 here; use the existing
    # active bus if present, otherwise default to bus 1 for a candidate pattern.
    base = np.where(current > 0, current, 1).astype(int)
    base = np.where(base == 2, 2, 1).astype(int)

    configs = []
    seen = set()

    def add(config):
        cfg = np.asarray(config, dtype=int)
        if cfg.size != base.size:
            return
        if np.any((cfg != 1) & (cfg != 2)):
            return
        if np.array_equal(cfg, base):
            return
        key = tuple(int(x) for x in cfg.tolist())
        if key in seen:
            return
        seen.add(key)
        configs.append(cfg.copy())

    # One-object flips: minimal topology interventions first.
    for i in range(base.size):
        cfg = base.copy()
        cfg[i] = 1 if base[i] == 2 else 2
        add(cfg)

    # Two-bus split patterns.
    if base.size >= 2:
        add(np.array([1 if i % 2 == 0 else 2 for i in range(base.size)], dtype=int))
        add(np.array([2 if i % 2 == 0 else 1 for i in range(base.size)], dtype=int))

    # Full transfer to the opposite bus is sometimes useful but is kept late.
    add(np.full(base.size, 2, dtype=int))
    add(np.full(base.size, 1, dtype=int))

    return configs[:max_configs]


def make_topology_candidates(env, obs, budget):
    """
    Topology actuator channel for DN/CCE.

    Candidate locations are selected by current stress, while the DN functional
    later decides whether topology relief is worth the structural damage.
    """
    if budget <= 0:
        return []

    candidates = []
    target_subs = stressed_substations(obs, limit=max(3, budget // 2))

    for sub_id in target_subs:
        for config in bus_configurations_for_substation(obs, sub_id, max_configs=4):
            try:
                action = make_set_bus_action(env, sub_id, config)
            except Exception:
                continue

            candidates.append({
                "kind": "topology",
                "label": f"sub {sub_id} set_bus {[int(x) for x in config.tolist()]}",
                "action": action,
            })

            if len(candidates) >= budget:
                return candidates

    return candidates


# =============================================================================
# LOOK-AHEAD / DN-CCE v0.4
# =============================================================================

def simulate(obs, action, horizon):
    try:
        if horizon == 1:
            sim_obs, _, done, info = obs.simulate(action)
        else:
            sim_obs, _, done, info = obs.simulate(action, time_step=horizon)

        exception = info.get("exception", []) if isinstance(info, dict) else []
        return sim_obs, bool(done), exception

    except Exception as exc:
        return None, True, [repr(exc)]


def stepwise_survival_forecast(env, obs, action, horizon):
    """
    Continuous life-extension forecast.

    Unlike the old +1000 terminal penalty, this distinguishes death after 1, 4,
    8, or 12 steps. First step uses the candidate action; the rest is do-nothing.
    """
    current = obs
    last_alive = None
    survival = 0
    exception = []

    for k in range(horizon):
        act = action if k == 0 else env.action_space()
        sim_obs, done, exc = simulate(current, act, 1)

        if sim_obs is None or done or exc:
            exception = exc
            return {
                "survival": survival,
                "terminal": True,
                "obs": last_alive,
                "exception": exception,
            }

        survival += 1
        last_alive = sim_obs
        current = sim_obs

    return {
        "survival": survival,
        "terminal": False,
        "obs": last_alive,
        "exception": [],
    }


def risk_from_alive_obs(sim_obs, terminal, previous_obs):
    if sim_obs is None:
        return {
            "terminal": True,
            "rho": 10.0,
            "score": 100.0,
            "dn": 10.0,
            "dd": 10.0,
            "topo": 1.0,
            "d_cut": 1.0,
            "d_island": 1.0,
            "n_components": 999,
            "bridge_count": 999,
            "largest_component": 0,
        }

    score, dn, dd, info = structural_score(sim_obs, previous_obs)

    return {
        "terminal": bool(terminal),
        "rho": get_max_rho(sim_obs),
        "score": score,
        "dn": dn,
        "dd": dd,
        "topo": info["topo"],
        "d_cut": info["d_cut"],
        "d_island": info["d_island"],
        "n_components": info["n_components"],
        "bridge_count": info["bridge_count"],
        "largest_component": info["largest_component"],
    }


def rho_excess(rho):
    return float(max(0.0, rho - RHO_SOFT) / max(1.0 - RHO_SOFT, EPS))


def topology_damage(now_info, baseline_h12, h1, h12):
    """
    Structural-damage term.

    The key protection: immediate component growth is punished relative to the
    actual current graph. This prevents rho relief by cutting the network into
    islands from being treated as a free improvement.
    """
    now_components = int(now_info["n_components"])
    now_bridges = int(now_info["bridge_count"])

    base12_components = int(baseline_h12["n_components"])
    base12_bridges = int(baseline_h12["bridge_count"])

    h1_components = int(h1["n_components"])
    h12_components = int(h12["n_components"])

    h1_bridge_count = int(h1["bridge_count"])
    h12_bridge_count = int(h12["bridge_count"])

    immediate_component_damage = max(0.0, h1_components - now_components) / 10.0
    horizon_component_damage = max(0.0, h12_components - base12_components) / 10.0

    immediate_bridge_damage = max(0.0, h1_bridge_count - now_bridges) / 20.0
    horizon_bridge_damage = max(0.0, h12_bridge_count - base12_bridges) / 20.0

    island_damage = max(0.0, h1["d_island"] - now_info["d_island"])
    topo_damage = max(0.0, h1["topo"] - now_info["topo"])

    return float(np.clip(
        0.45 * immediate_component_damage
        + 0.15 * horizon_component_damage
        + 0.15 * immediate_bridge_damage
        + 0.10 * horizon_bridge_damage
        + 0.10 * island_damage
        + 0.05 * topo_damage,
        0.0,
        3.0,
    ))


def candidate_action_cost(candidate):
    if candidate["kind"] == "do_nothing":
        return 0.000
    if candidate["kind"] == "storage":
        return 0.015
    if candidate["kind"] == "redispatch":
        return 0.025
    if candidate["kind"] == "topology":
        return 0.045
    return 0.050


def dn_objective(candidate, h1_forecast, h12_forecast, now_info, baseline_h12):
    h1 = h1_forecast["risk"]
    h12 = h12_forecast["risk"]

    life_loss = (H12 - h12_forecast["survival"]) / max(H12, 1)
    topo_loss = topology_damage(now_info, baseline_h12, h1, h12)

    objective = (
        0.55 * h1["score"]
        + 0.95 * h12["score"]
        + 0.55 * rho_excess(h1["rho"])
        + 0.70 * rho_excess(h12["rho"])
        + 2.20 * topo_loss
        + 1.60 * life_loss
        + candidate_action_cost(candidate)
    )

    return float(objective), float(life_loss), float(topo_loss)


def evaluate_candidate(env, obs, candidate, now_info, baseline_h12):
    h1_raw = stepwise_survival_forecast(env, obs, candidate["action"], H1)
    h12_raw = stepwise_survival_forecast(env, obs, candidate["action"], H12)

    h1_risk = risk_from_alive_obs(h1_raw["obs"], h1_raw["terminal"], obs)
    h12_risk = risk_from_alive_obs(h12_raw["obs"], h12_raw["terminal"], obs)

    h1 = {**h1_raw, "risk": h1_risk}
    h12 = {**h12_raw, "risk": h12_risk}

    objective, life_loss, topo_loss = dn_objective(
        candidate,
        h1,
        h12,
        now_info,
        baseline_h12,
    )

    return {
        "candidate": candidate,
        "h1": h1,
        "h12": h12,
        "objective": objective,
        "life_loss": life_loss,
        "topology_damage": topo_loss,
    }


def make_all_candidates(env, obs, now_info):
    do_nothing = {
        "kind": "do_nothing",
        "label": "DO NOTHING",
        "action": env.action_space(),
    }

    if now_info["topo"] >= 0.01 or now_info["d_cut"] > 0.0 or now_info["d_island"] > 0.0:
        storage_budget = 4
        redispatch_budget = 4
        topology_budget = 10
    else:
        storage_budget = 4
        redispatch_budget = 4
        topology_budget = 10

    candidates = [do_nothing]
    candidates += make_storage_candidates(env, obs, storage_budget)
    candidates += make_redispatch_candidates(env, obs, redispatch_budget)
    candidates += make_topology_candidates(env, obs, topology_budget)

    # De-duplicate by label while preserving order.
    unique = []
    seen = set()
    for candidate in candidates:
        if candidate["label"] in seen:
            continue
        seen.add(candidate["label"])
        unique.append(candidate)

    return unique[:CCE_BUDGET]


def choose_action(env, obs, previous_obs):
    _, _, _, now_info = structural_score(obs, previous_obs)

    candidates = make_all_candidates(env, obs, now_info)

    # First evaluate do-nothing to define the local baseline functional.
    baseline_result = evaluate_candidate(
        env,
        obs,
        candidates[0],
        now_info,
        risk_from_alive_obs(obs, False, previous_obs),
    )
    baseline_h12 = baseline_result["h12"]["risk"]

    evaluated = [baseline_result]

    for candidate in candidates[1:]:
        evaluated.append(evaluate_candidate(env, obs, candidate, now_info, baseline_h12))

    evaluated.sort(key=lambda result: result["objective"])
    best = evaluated[0]

    accepted = [
        result for result in evaluated[1:]
        if result["objective"] < baseline_result["objective"] - 1e-6
    ]

    if best["candidate"]["kind"] == "do_nothing":
        return env.action_space(), {
            "decision": "WAIT",
            "label": "DO NOTHING",
            "reason": (
                f"best is baseline; "
                f"J0={baseline_result['objective']:.5f}; "
                f"survival={baseline_result['h12']['survival']}/{H12}; "
                f"checked={len(candidates)}"
            ),
            "checked": len(candidates),
            "accepted": len(accepted),
            "best_kind": "do_nothing",
        }

    return best["candidate"]["action"], {
        "decision": "ACT",
        "label": best["candidate"]["label"],
        "reason": (
            f"kind={best['candidate']['kind']}; "
            f"J={best['objective']:.5f} < J0={baseline_result['objective']:.5f}; "
            f"life={best['h12']['survival']}/{H12}; "
            f"life_loss={best['life_loss']:.3f}; "
            f"topo_damage={best['topology_damage']:.3f}; "
            f"H1(rho={best['h1']['risk']['rho']:.3f},comp={best['h1']['risk']['n_components']},"
            f"topo={best['h1']['risk']['topo']:.3f}); "
            f"H12(rho={best['h12']['risk']['rho']:.3f},comp={best['h12']['risk']['n_components']},"
            f"topo={best['h12']['risk']['topo']:.3f})"
        ),
        "checked": len(candidates),
        "accepted": len(accepted),
        "best_kind": best["candidate"]["kind"],
    }




class DNCCEAgent:
    """
    CodaBench/Grid2Op-compatible DN/CCE agent.

    This is the competition-facing wrapper around the DN/CCE v0.4 controller.
    It keeps only the online control loop: observation -> DN/CCE -> action.
    Benchmark code, deterministic local reset code and printing are intentionally
    excluded from the submission package.
    """

    def __init__(self, env):
        self.env = env
        self.previous_obs = None
        self.n_calls = 0
        self.action_kinds = {"storage": 0, "redispatch": 0, "topology": 0, "do_nothing": 0}

    def reset(self, observation=None):
        self.previous_obs = None
        self.n_calls = 0
        self.action_kinds = {"storage": 0, "redispatch": 0, "topology": 0, "do_nothing": 0}

    def act(self, observation, reward=None, done=False):
        """Return a Grid2Op action for the current observation."""
        if done:
            return self.env.action_space()

        try:
            action, info = choose_action(self.env, observation, self.previous_obs)
            kind = info.get("best_kind", "do_nothing")
            self.action_kinds[kind] = self.action_kinds.get(kind, 0) + 1
        except Exception:
            # Competition-safe fallback: never crash the evaluator because of
            # one failed candidate construction or simulator edge case.
            action = self.env.action_space()

        self.previous_obs = observation
        self.n_calls += 1
        return action


def make_agent(env, this_directory_path=None):
    return DNCCEAgent(env)
