"""Deterministic evaluation and live or MP4 playback of the same Warp rollout."""
import argparse
import copy
import csv
import os
from pathlib import Path
import sys
import time

if "--render" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "glfw")

import torch
from env import Door, METRICS, wp
from policy import History, Oracle, Policy


class Replay:
    def __init__(self, env, path):
        import mujoco as mj
        self.mj = mj
        self.env = env
        self.m = m = copy.copy(env.m)
        for key, arr in env.model.items():
            dst = getattr(m, key)
            dst[:] = arr[0].cpu().numpy().reshape(dst.shape)
        self.d = d = mj.MjData(m)
        d.mocap_pos[:] = wp.to_torch(env.d.mocap_pos)[0].cpu().numpy()
        d.mocap_quat[:] = wp.to_torch(env.d.mocap_quat)[0].cpu().numpy()
        self.record = path is not None
        if self.record:
            import imageio_ffmpeg
            path.parent.mkdir(parents=True, exist_ok=True)
            self.viewer = mj.Renderer(m, height=640, width=960)
            self.writer = imageio_ffmpeg.write_frames(str(path), (960, 640), fps=env.hz/2,
                                                     codec="libx264", quality=8)
            next(self.writer)
            cam = mj.MjvCamera()
        else:
            import mujoco.viewer
            self.viewer = mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False)
            cam = self.viewer.cam
        self.cam = cam
        cam.lookat[:] = m.stat.center
        cam.distance, cam.azimuth, cam.elevation = m.stat.extent, m.vis.global_.azimuth, m.vis.global_.elevation
        self.start = time.monotonic()

    def draw(self):
        e, d = self.env, self.d
        if self.record and e.t % 2:
            return True
        if not self.record and not self.viewer.is_running():
            return False
        d.qpos[:] = e.q[0].cpu().numpy()
        d.qvel[:] = e.v[0].cpu().numpy()
        d.ctrl[:] = e.target[0].cpu().numpy()
        d.time = e.t/e.hz
        self.mj.mj_forward(self.m, d)
        if self.record:
            self.viewer.update_scene(d, camera=self.cam)
            self.writer.send(self.viewer.render().tobytes())
        else:
            self.viewer.sync()
            time.sleep(max(0, self.start+d.time-time.monotonic()))
        return True

    def close(self):
        if self.record:
            self.writer.close()
        self.viewer.close()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--oracle", action="store_true", help="explicit privileged diagnostic only")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--envs", type=int)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--clean", action="store_true")
    parser.add_argument("--csv", type=Path)
    play = parser.add_mutually_exclusive_group()
    play.add_argument("--render", action="store_true")
    play.add_argument("--record", type=Path)
    args = parser.parse_args()
    if any(x is not None and x <= 0 for x in (args.episodes, args.envs)):
        parser.error("envs and episodes must be positive")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    reactive = cfg["method"] == "reactive"
    oracle = not reactive and ck.get("stage") == "oracle"
    if oracle != args.oracle:
        parser.error("Only a stage 1 non-reactive checkpoint requires --oracle. Use deploy.pt for normal evaluation.")
    playback = args.render or args.record
    episodes = args.episodes or (1 if playback else 4096)
    cfg["envs"] = min(episodes, args.envs or cfg["envs"])
    cfg["seed"] = args.seed
    env = Door(cfg, args.fixed, not args.clean)
    adapted = not (oracle or reactive)
    policy = Policy(cfg, env.dim, adapted).cuda().eval()
    policy.load_state_dict(ck["policy"])
    if oracle:
        teacher = Oracle(cfg, env.dim).cuda().eval()
        teacher.load_state_dict(ck["teacher"])
    del ck
    hist = History(env, cfg["learn"]["history"] if adapted else 3, cfg["learn"]["rollout"])
    sums = torch.zeros(len(METRICS), device="cuda")
    mode = "oracle" if oracle else "policy"
    domain = "fixed" if args.fixed else "dr"
    noise = "clean" if args.clean else "noisy"
    path = args.csv or args.checkpoint.parent/f"eval_{mode}_{domain}_{noise}_{args.seed}_{episodes}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{cfg['method']} | privileged={oracle} | fixed={args.fixed} | noise={not args.clean}")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", *METRICS])
        for start in range(0, episodes, env.n):
            hist.start(policy.normalize(env.reset()))
            replay = Replay(env, args.record) if playback and start == 0 else None
            try:
                for _ in range(env.horizon):
                    if replay and env.failed[0].item():
                        print(f"Replay stopped at safety termination t={env.t/env.hz:.2f}s")
                        replay.close()
                        replay = None
                    if replay and not replay.draw():
                        return
                    x = hist.current()
                    if env.t < env.settle:
                        action = env.previous
                    elif oracle:
                        action = policy.act(x, teacher.latent(teacher.inputs(env)))
                    else:
                        action = policy(x)
                    obs, _, _ = env.step(action)
                    hist.append(policy.normalize(obs))
            finally:
                if replay:
                    replay.close()
            results = env.metrics()[:episodes-start]
            sums += results.sum(0)
            for i, row in enumerate(results.tolist(), start+1):
                writer.writerow([i, *row])
            count = start+len(results)
            avg = dict(zip(METRICS, (sums/count).tolist()))
            print(f"episodes={count} G={avg['grasp']:.2%} S={avg['open']:.2%} "
                  f"unlock={avg['unlock_rate']:.2%} max_knob={avg['knob_deg']:.3f}° "
                  f"max_hinge={avg['hinge_deg']:.3f}° return={avg['return']:.3f} "
                  f"active_return={avg['active_return']:.3f} failed={avg['failed']:.2%}", flush=True)
    print(" ".join(f"{key}={avg[key]:.5g}" for key in (
        "r_reach", "r_knob", "r_hinge", "pen_action", "pen_change", "pinch_rate", "full_rate")))


if __name__ == "__main__":
    main()
