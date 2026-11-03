import os
import random
import sys
import time
from pathlib import Path

import grid2op
import numpy as np


# Allow running directly with:
# python3 examples/run_idf2023.py
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from submission.dn_controller import (
    RHO_ACT_THRESHOLD,
    choose_action,
    get_max_rho,
    structural_score,
)


ENV_NAME = "l2rpn_idf_2023"
CHRONIC_ID = 0
FIXED_SEED = 20260626
MAX_STEPS = 300


def set_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_env():
    set_seeds(FIXED_SEED)

    env = grid2op.make(ENV_NAME)
    env.seed(FIXED_SEED)
    env.set_id(CHRONIC_ID)

    obs = env.reset()
    return env, obs


def run_do_nothing():
    env, obs = make_env()

    peak = get_max_rho(obs)
    rho_gt_1 = 0
    done = False
    exception = []

    for step in range(MAX_STEPS):
        rho = get_max_rho(obs)
        peak = max(peak, rho)

        if rho > 1.0:
            rho_gt_1 += 1

        obs, _, done, info = env.step(env.action_space())

        if done:
            exception = info.get("exception", [])
            break

    env.close()

    return {
        "steps": step + 1,
        "peak": peak,
        "rho_gt_1": rho_gt_1,
        "done": done,
        "exception": exception,
    }


def run_dn_cce():
    env, obs = make_env()

    previous_obs = None

    peak = get_max_rho(obs)
    rho_gt_1 = 0

    actions = 0
    decisions = 0
    checked_total = 0
    accepted_total = 0

    action_kinds = {
        "storage": 0,
        "redispatch": 0,
        "topology": 0,
        "do_nothing": 0,
    }

    done = False
    exception = []

    for step in range(MAX_STEPS):
        rho = get_max_rho(obs)
        peak = max(peak, rho)

        if rho > 1.0:
            rho_gt_1 += 1

        _, _, _, topo_info = structural_score(obs, previous_obs)

        must_decide = (
            rho >= RHO_ACT_THRESHOLD
            or topo_info["topo"] > 0.001
            or topo_info["d_island"] > 0.0
            or topo_info["disconnected_topo_fraction"] > 0.0
        )

        if must_decide:
            decisions += 1

            action, decision_info = choose_action(
                env,
                obs,
                previous_obs,
            )

            checked_total += decision_info["checked"]
            accepted_total += decision_info["accepted"]

            kind = decision_info.get(
                "best_kind",
                "do_nothing",
            )

            action_kinds[kind] = (
                action_kinds.get(kind, 0) + 1
            )

            if decision_info["decision"] == "ACT":
                actions += 1

        else:
            action = env.action_space()

        previous_obs = obs
        obs, _, done, info = env.step(action)

        if done:
            exception = info.get("exception", [])
            break

    env.close()

    return {
        "steps": step + 1,
        "peak": peak,
        "rho_gt_1": rho_gt_1,
        "done": done,
        "exception": exception,
        "actions": actions,
        "decisions": decisions,
        "checked": checked_total,
        "accepted": accepted_total,
        "action_kinds": action_kinds,
    }


def main():
    started = time.time()

    print("=" * 72)
    print("Grid2Op DN / CCE v0.4 reference experiment")
    print("=" * 72)
    print(f"Environment: {ENV_NAME}")
    print(f"Chronic ID:  {CHRONIC_ID}")
    print(f"Fixed seed:  {FIXED_SEED}")
    print(f"Horizon:     {MAX_STEPS} steps")
    print("=" * 72)

    baseline = run_do_nothing()

    print("\nDO NOTHING RESULT")
    print("-" * 72)
    print(f"steps:          {baseline['steps']}")
    print(f"peak_rho:       {baseline['peak']:.6f}")
    print(f"rho_gt_1_steps: {baseline['rho_gt_1']}")
    print(f"done:           {baseline['done']}")
    print(f"exception:      {baseline['exception']}")

    result = run_dn_cce()

    print("\nDN / CCE v0.4 RESULT")
    print("-" * 72)
    print(f"steps:               {result['steps']}")
    print(f"peak_rho:            {result['peak']:.6f}")
    print(f"rho_gt_1_steps:      {result['rho_gt_1']}")
    print(f"done:                {result['done']}")
    print(f"exception:           {result['exception']}")
    print(f"DN actions:          {result['actions']}")
    print(f"DN decisions:        {result['decisions']}")
    print(f"candidates checked:  {result['checked']}")
    print(f"accepted candidates: {result['accepted']}")
    print(f"action kinds:        {result['action_kinds']}")

    print("\nFINAL COMPARISON")
    print("-" * 72)
    print(f"Do Nothing steps: {baseline['steps']}")
    print(f"DN v0.4 steps:    {result['steps']}")
    print(
        f"Delta steps:      "
        f"{result['steps'] - baseline['steps']:+d}"
    )

    if result["steps"] > baseline["steps"]:
        print(
            "VERDICT: v0.4 extends survival "
            "on this fixed deterministic scenario."
        )
    elif result["steps"] == baseline["steps"]:
        print(
            "VERDICT: v0.4 does not extend survival "
            "on this fixed deterministic scenario."
        )
    else:
        print(
            "VERDICT: v0.4 performs worse than Do Nothing "
            "on this fixed deterministic scenario."
        )

    print(
        f"Elapsed wall time: "
        f"{time.time() - started:.2f} s"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()