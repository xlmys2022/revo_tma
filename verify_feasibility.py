"""Contact-only door opening test in the unmodified fixed Door environment."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

if "--record" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from scene import FINGERS, build, config, transmission


TURN_START = 5.75  # seconds after settling


def smooth(x):
    x = np.clip(x, 0, 1)
    return x*x*(3 - 2*x)


def reference(cfg):
    """Plan in separate scratch data. No writes to the rollout model or state."""
    m = build(cfg)
    d = mj.MjData(m)
    active, passive, drivers, ratios, _ = transmission(m)
    p = cfg["sim"]
    initial = np.array(p["initial"])
    kp = m.actuator_gainprm[:, 0]
    kd = -m.actuator_biasprm[:, 2]
    mj.mj_forward(m, d)
    center = d.geom("rim").xpos.copy()
    pivot = d.body("panel").xpos.copy()
    wrist = d.body("link_6")
    # Knob centre in the palm frame (m). The initial roll leaves room for
    # turning the wrist without sweeping the fingers into the strike plate.
    offset = np.array([.0595, .014, .090])
    roll, tilt, yaw = -1.9, .45, -.35

    def arm(spin=0., hinge=0., backoff=0.):
        door = Rotation.from_rotvec([0, 0, hinge]).as_matrix()
        rot = door @ Rotation.from_euler("XYZ", [roll+spin, tilt, yaw]).as_matrix()
        pos = pivot + door @ (center-pivot-[backoff, 0, 0]) - rot @ offset

        def error(q):
            d.qpos[:6] = q
            mj.mj_kinematics(m, d)
            return np.r_[wrist.xpos-pos, .14*(wrist.xmat-rot.ravel())]

        result = least_squares(error, initial[:6], gtol=1e-11)
        if not result.success or np.linalg.norm(result.fun) > 1e-5:
            raise ValueError("Wrist pose outside IK tolerance")
        return result.x

    def forward(q, fingers):
        d.qpos[active] = np.r_[q, fingers]
        d.qpos[passive] = ratios*d.qpos[drivers]
        mj.mj_forward(m, d)

    # Find the four joint angles at first touch using the actual collision meshes.
    grip = arm()
    rim = m.geom("rim").id
    pads = [[m.geom(f"right_{f}_{part}_link_collision_0").id
             for part in ("distal", "touch")] for f in FINGERS]

    def hand(angles):
        return np.r_[angles[0], 1.45, angles[1:], .04]

    def gaps(angles):
        forward(grip, hand(angles))
        return [min(mj.mj_geomDistance(m, d, g, rim, .1, None) for g in pair)
                for pair in pads]

    fit = least_squares(gaps, [.39, .34, .4, .46], gtol=1e-10)
    if not fit.success or np.max(np.abs(fit.fun)) > 1e-5:
        raise ValueError("Could not locate the four pad contacts")
    touch = hand(fit.x)
    spread = touch - [.24, 0, .20, .22, .22, 0]
    closed = touch + 1.18*np.array([.27, 0, .08, .12, .125, 0])

    def target(q, fingers):
        forward(q, touch)
        # Gravity and damping compensation are position offsets only.
        return np.r_[q, fingers] + d.qfrc_bias[active]/kp

    pre = target(arm(backoff=.065), spread)
    ready = target(grip, spread)
    held = target(grip, closed)
    hz = p["control_hz"]
    time = np.arange(1, int(hz*p["seconds"])+1)/hz - p["settle"]
    u = time[:, None]
    goals = (initial + (pre-initial)*smooth(u/3.2)
             + (ready-pre)*smooth((u-3.2)/.9)
             + (held-ready)*smooth((u-4.15)/.45))

    # Continue rolling during the push to compensate for fingertip slip.
    # These are desired wrist poses, never targets for the knob or hinge joints.
    duration = 1.1

    def waypoint(t):
        opening = smooth((t-1.42)/duration)
        spin = 1.15*smooth(t/1.82) + .33*opening
        return target(arm(spin, .448*opening), closed)

    knots = np.linspace(0, 1.42+duration, 24)
    path = CubicSpline(knots, [waypoint(t) for t in knots], bc_type="clamped")
    t = np.clip(time-TURN_START, 0, knots[-1])
    goals += path(t) - held + .9*path(t, 1)*kd/kp
    return goals


def simulate(env, goals, record=None):
    """The only control input in the live experiment is a normalized action."""
    import torch
    from env import METRICS, wp

    env.reset()
    history = []
    torque = wp.to_torch(env.d.actuator_force)
    applied = wp.to_torch(env.d.qfrc_applied)
    external = wp.to_torch(env.d.xfrc_applied)
    # Only one world. Ignore inactive slots in Warp's shared contact buffer.
    slots = torch.arange(env.d.naconmax, device=env.target.device)
    geoms = wp.to_torch(env.d.contact.geom)
    distances = wp.to_torch(env.d.contact.dist)
    replay = None
    if record:
        from eval import Replay
        replay = Replay(env, record)

    try:
        for goal in torch.as_tensor(goals, device=env.target.device, dtype=env.target.dtype):
            action = ((goal-env.target)/env.delta).clamp(-1, 1)
            if env.t < env.settle:
                action.zero_()
            env.step(action)
            # Snapshot after forward(), at exactly the sampling time of Door._reward.
            rim = (slots < env.ncon[0]) & (geoms == env.rim).any(dim=1)
            history.append({
                "q": env.q[0].clone(), "target": env.target[0].clone(), "action": action[0],
                "torque": torque[0].clone(), "contact": env.contact[0].clone(),
                "force": env.raw[0].norm(dim=-1), "held": env.held[0].clone(),
                "failed": env.failed[0].clone(),
                "external": torch.maximum(applied.abs().amax(), external.abs().amax()),
                "rim_depth_mm": (-1000*distances.masked_fill(~rim, 0).amin()).clamp_min(0),
            })
            if replay:
                zoom = smooth((env.t/env.hz-4)/3)
                replay.cam.lookat[:] = (1-zoom)*env.m.stat.center + zoom*np.array([.606, 0, .573])
                replay.cam.distance = 1.35 - .92*zoom
                replay.cam.azimuth = -58 + 36*zoom
                replay.cam.elevation = -22 - 32*zoom
                replay.draw()
    finally:
        if replay:
            replay.close()

    metrics = dict(zip(METRICS, env.metrics()[0].tolist(), strict=True))
    trace = {k: torch.stack([s[k] for s in history]).cpu().numpy() for k in history[0]}
    if env.t != env.horizon or not all(np.isfinite(v).all() for v in trace.values()):
        raise RuntimeError("Incomplete or non-finite rollout")
    return trace, metrics


def assess(cfg, m, trace, metrics):
    """Require a single continuous grasp. Independent episode maxima cannot pass."""
    p = cfg["sim"]
    hz = p["control_hz"]
    q = trace["q"]
    time = np.arange(1, len(q)+1)/hz
    hinge, knob = np.rad2deg(q[:, -3:-1]).T
    bolt = q[:, -1]*1000
    full = trace["contact"][:, 0] & (trace["contact"][:, 1:].sum(axis=1) >= 2)
    retracted = (knob >= p["release_deg"]) & (bolt >= 1000*p["latch_overlap"])
    before_turn = time <= p["settle"] + TURN_START
    stable = (trace["held"] >= hz) & full
    locked = (hinge < 1) & (knob < p["release_deg"]) & (bolt < 1000*p["latch_overlap"])

    # Require the grasp before the commanded roll, then the bolt travel and
    # 35 degrees before leaving the jamb. Keep contact through the 20-degree test.
    def first(mask):
        indices = np.flatnonzero(mask)
        return int(indices[0]) if indices.size else None

    grip = first(stable & before_turn & locked)
    unlock = None
    turn = opened = None
    if grip is not None:
        uninterrupted = np.logical_and.accumulate(full[grip:])
        valid = np.zeros_like(full)
        valid[grip:] = uninterrupted
        unlock = first(valid & ~before_turn & retracted)
        turn = first(valid & ~before_turn & retracted & (knob >= 35) & (hinge < 1))
        if turn is not None:
            valid[:turn] = False
            valid[turn:] &= np.logical_and.accumulate(retracted[turn:])
            opened = first(valid & (hinge >= 20) & (knob >= 35))

    def event(i):
        if i is None:
            return None
        return dict(time_s=float(time[i]), hinge_deg=float(hinge[i]), knob_deg=float(knob[i]),
                    bolt_mm=float(bolt[i]), held_steps=int(trace["held"][i]),
                    fingers=[name for name, hit in zip(FINGERS, trace["contact"][i]) if hit])

    _, passive, drivers, ratios, speed = transmission(m)
    coupling = q[:, passive] - ratios*q[:, drivers]
    bolt_error = q[:, -1] - m.eq_data[-1, 1]*q[:, -2]
    limits = np.minimum(speed/hz, np.repeat(p["increment"], 6))
    changes = np.diff(trace["target"], axis=0, prepend=[p["initial"]])
    lo, hi = m.actuator_ctrlrange.T
    thumb = m.actuator("thumb_proximal").id
    saturated = np.abs(trace["torque"][:, thumb]) >= m.actuator_forcerange[thumb, 1]-1e-5
    controls_ok = (not trace["external"].any() and not trace["action"][time <= p["settle"]].any()
                   and np.abs(trace["action"]).max() <= 1 and np.all(np.abs(changes) <= limits+1e-6)
                   and np.all((trace["target"] >= lo-1e-6) & (trace["target"] <= hi+1e-6))
                   and np.all(np.abs(trace["torque"]) <= m.actuator_forcerange[:, 1]+1e-5))
    passed = (opened is not None and controls_ok and metrics["grasp"] and metrics["open"]
              and not metrics["failed"] and not trace["failed"].any())
    return dict(passed=bool(passed), controls_ok=bool(controls_ok), metrics=metrics,
                stable_grasp=event(grip), unlock=event(unlock), turn_35=event(turn), open_20=event(opened),
                final=event(-1), continuous_to_end=bool(grip is not None and full[grip:].all()),
                max_abs_action=float(np.abs(trace["action"]).max()),
                thumb_at_limit_steps=int(saturated.sum()),
                max_rim_depth_mm=float(trace["rim_depth_mm"].max()),
                max_coupling_error_rad=float(np.abs(coupling).max()),
                max_bolt_error_mm=float(1000*np.abs(bolt_error).max()),
                max_bolt_mm=float(bolt.max()))


def save_trace(path, m, trace, hz):
    names = [m.actuator(i).name for i in range(m.nu)]
    q = trace["q"]
    columns = {"time_s": np.arange(1, len(q)+1)/hz, "hinge_deg": np.rad2deg(q[:, -3]),
               "knob_deg": np.rad2deg(q[:, -2]), "bolt_mm": 1000*q[:, -1],
               "held_steps": trace["held"], "failed": trace["failed"].astype(int),
               "rim_depth_mm": trace["rim_depth_mm"], "max_abs_external": trace["external"]}
    for i, name in enumerate(FINGERS):
        columns[f"hit_{name}"] = trace["contact"][:, i].astype(int)
        columns[f"force_{name}_N"] = trace["force"][:, i]
    for key in ("action", "target", "torque"):
        for i, name in enumerate(names):
            columns[f"{key}_{name}"] = trace[key][:, i]
    for i in range(m.nq):
        columns[f"q_{m.joint(i).name}"] = q[:, i]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/feasibility"))
    parser.add_argument("--repeats", type=int, default=3, help="Independent fixed resets")
    parser.add_argument("--record", action="store_true", help="Save the first rollout as MP4")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    from env import Door
    cfg = config()
    goals = reference(cfg)
    env = Door(dict(cfg, envs=1), fixed=True, noisy=False)
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(args.repeats):
        record = args.out/"rollout.mp4" if args.record and i == 0 else None
        trace, metrics = simulate(env, goals, record)
        result = assess(cfg, env.m, trace, metrics)
        save_trace(args.out/f"trace_{i+1}.csv", env.m, trace, env.hz)
        results.append(result)
        print(f"Run {i+1} {'PASS' if result['passed'] else 'FAIL'} | "
              f"grasp={result['stable_grasp']} turn={result['turn_35']} "
              f"open={result['open_20']} final={result['final']}", flush=True)
    passed = sum(r["passed"] for r in results)
    report = dict(backend="Door / MuJoCo Warp", fixed=True, noisy=False,
                  control_hz=env.hz, physics_hz=cfg["sim"]["physics_hz"], steps=env.horizon,
                  passed=passed, runs=results)
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"{passed}/{len(results)} passed. Results in {args.out}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
