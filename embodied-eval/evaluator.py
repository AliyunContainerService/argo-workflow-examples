#!/usr/bin/env python3
"""
VLA (Vision-Language-Action) Policy Rollout Evaluator
======================================================
Per-pod evaluator simulating a manipulation policy's performance on a
LIBERO-style benchmark task. Produces a JSON report consumed by the
aggregator stage.

Inputs (env vars):
  TASK_INDEX        - global index (0..N-1)
  EPISODES          - episodes per task (default 8)
  POLICY_NAME       - policy id, e.g. "openvla-7b" (default "openvla-7b")
  OUT_DIR           - output directory (default /mnt/results)
"""
import json, os, random, time
from datetime import datetime

# ----------------- Task taxonomy -----------------
TASK_FAMILIES = [
    ("pick_place_cube",     "Pick the red cube and place it on the blue plate"),
    ("open_drawer",         "Open the top drawer of the cabinet"),
    ("close_drawer",        "Close the bottom drawer"),
    ("press_button",        "Press the green button until it lights up"),
    ("stack_cups",          "Stack the small cup on the large cup"),
    ("pour_water",          "Pour water from the kettle into the mug"),
    ("flip_switch",         "Flip the light switch to the on position"),
    ("hang_mug",            "Hang the mug on the wooden rack"),
    ("turn_faucet",         "Turn the faucet handle clockwise"),
    ("insert_peg",          "Insert the peg into the matching hole"),
]

SCENES = ["kitchen", "office", "lab", "tabletop", "workshop"]

DIFFICULTY = {
    "pick_place_cube": 0.18,
    "open_drawer":     0.25,
    "close_drawer":    0.20,
    "press_button":    0.10,
    "stack_cups":      0.42,
    "pour_water":      0.55,
    "flip_switch":     0.15,
    "hang_mug":        0.48,
    "turn_faucet":     0.30,
    "insert_peg":      0.62,
}


def policy_skill(policy_name: str) -> float:
    return {
        "openvla-7b":   0.86,
        "rt-2-x":       0.82,
        "diffusion-pi": 0.78,
        "octo-base":    0.74,
        "random":       0.10,
    }.get(policy_name, 0.80)


def rollout(task_family: str, scene: str, seed: int, policy: str):
    rng = random.Random(seed)
    base = 1.0 - DIFFICULTY[task_family]
    skill = policy_skill(policy)
    scene_bonus = {"lab": 0.05, "tabletop": 0.04, "office": 0.0,
                   "kitchen": -0.03, "workshop": -0.05}[scene]
    p_success = max(0.0, min(0.98, base * skill + scene_bonus + rng.gauss(0, 0.04)))
    success = rng.random() < p_success
    cap = 200
    if success:
        steps = max(20, int(rng.gauss(80 - 30 * skill, 18)))
    else:
        steps = min(cap, int(rng.gauss(160, 25)))
    smooth = max(0.0, min(1.0, rng.gauss(0.78 if success else 0.55, 0.08)))
    final_dist = abs(rng.gauss(0.012, 0.005)) if success \
        else abs(rng.gauss(0.18, 0.06))
    return {
        "success": success,
        "steps": steps,
        "smoothness": round(smooth, 4),
        "final_distance": round(final_dist, 4),
        "p_success_est": round(p_success, 4),
    }


def main():
    task_index = int(os.environ.get("TASK_INDEX", "0"))
    episodes   = int(os.environ.get("EPISODES", "8"))
    policy     = os.environ.get("POLICY_NAME", "openvla-7b")
    out_dir    = os.environ.get("OUT_DIR", "/mnt/results")
    os.makedirs(out_dir, exist_ok=True)

    family_id = task_index % len(TASK_FAMILIES)
    family, instruction = TASK_FAMILIES[family_id]
    scene = SCENES[(task_index // len(TASK_FAMILIES)) % len(SCENES)]

    print(f"[eval] task#{task_index} family={family} scene={scene} "
          f"policy={policy} episodes={episodes}", flush=True)

    t0 = time.time()
    eps = []
    for k in range(episodes):
        seed = task_index * 10_000 + k
        ep = rollout(family, scene, seed, policy)
        eps.append(ep)
        time.sleep(0.4 + (ep["steps"] / 1000.0))
        print(f"  ep{k:02d} success={ep['success']} steps={ep['steps']} "
              f"smooth={ep['smoothness']:.2f}", flush=True)

    succ = sum(1 for e in eps if e["success"])
    result = {
        "task_index":   task_index,
        "task_family":  family,
        "instruction":  instruction,
        "scene":        scene,
        "policy":       policy,
        "episodes":     episodes,
        "successes":    succ,
        "success_rate": round(succ / episodes, 4),
        "avg_steps":    round(sum(e["steps"] for e in eps) / episodes, 2),
        "avg_smoothness": round(
            sum(e["smoothness"] for e in eps) / episodes, 4),
        "avg_final_distance": round(
            sum(e["final_distance"] for e in eps) / episodes, 4),
        "wall_seconds": round(time.time() - t0, 2),
        "host":         os.environ.get("HOSTNAME", "?"),
        "timestamp":    datetime.utcnow().isoformat() + "Z",
        "episodes_detail": eps,
    }

    out_path = os.path.join(out_dir, f"result-{task_index:06d}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    summary = {k: result[k] for k in (
        "task_index", "task_family", "scene", "episodes", "successes",
        "success_rate", "avg_steps", "avg_smoothness", "avg_final_distance")}
    with open("/tmp/result.json", "w") as f:
        json.dump(summary, f)

    print(f"[eval] DONE task#{task_index} -> {out_path} "
          f"sr={result['success_rate']}", flush=True)


if __name__ == "__main__":
    main()
