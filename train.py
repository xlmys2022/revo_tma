"""Oracle PPO, online adaptation, and short GPU benchmarks."""
import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import torch

from env import Door, METRICS
from policy import History, Oracle, Policy, optimize, rollout
from scene import config


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def plot(folder, adapting):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (folder/"train.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, keys in zip(axes, [["mse" if adapting else "reward"], ["grasp", "unlock_rate", "open"]]):
        for key in keys:
            pairs = [(int(r["steps"]), float(r[key])) for r in rows if r.get(key)]
            if pairs:
                x, y = zip(*pairs)
                ax.plot(x, y, ".-", label=key)
        ax.grid(alpha=.25)
        ax.set_xlabel("policy samples")
        if ax.lines:
            ax.legend()
        else:
            ax.text(.5, .5, "No complete episode yet", ha="center", transform=ax.transAxes)
    axes[1].set_ylim(-.03, 1.03)
    fig.savefig(folder/"curve.png", dpi=120)
    plt.close(fig)


def parse():
    defaults = config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["oracle", "adapt"])
    parser.add_argument("--method", choices=defaults["methods"])
    parser.add_argument("--fixed", action="store_true", help="nominal physics, no domain sampling")
    parser.add_argument("--envs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--clean-updates", type=int, help="absolute PPO update index to enable noise")
    parser.add_argument("--keep-updates", type=int, nargs="+", help="retain checkpoints at absolute update indices")
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--steps", type=int, help="additional active samples, rounded to rollout")
    limit.add_argument("--updates", type=int, help="additional optimizer iterations")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--resume", type=Path)
    init.add_argument("--from", dest="source", type=Path, help="stage 1 checkpoint for adaptation")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if any(x is not None and x <= 0 for x in (args.envs, args.steps, args.updates)):
        parser.error("envs, steps and updates must be positive")
    if args.keep_updates and min(args.keep_updates) <= 0:
        parser.error("--keep-updates requires positive update indices")
    if args.stage == "adapt" and not (args.resume or args.source):
        parser.error("adapt needs --from or --resume")
    if args.source and args.stage != "adapt":
        parser.error("--from is for stage 2")
    path = args.resume or args.source
    ck = torch.load(path, map_location="cpu", weights_only=True) if path else {}
    cfg = ck.get("cfg", defaults)
    if ck and ck.get("stage") != (args.stage if args.resume else "oracle"):
        parser.error("wrong training checkpoint stage")
    if args.resume and any((args.method, args.envs, args.fixed, args.seed is not None, args.clean_updates is not None)):
        parser.error("resume reuses checkpoint settings")
    if args.method:
        if args.source and cfg["methods"][cfg["method"]][0] != cfg["methods"][args.method][0]:
            parser.error("signal ablations need their own matching oracle")
        cfg["method"] = args.method
    if args.stage == "adapt" and (cfg["method"] == "reactive" or ck["method"] == "reactive"):
        parser.error("reactive has no adaptation stage")
    if args.resume and "opt" not in ck:
        parser.error("resume requires a full training checkpoint (last.pt)")
    for key in ("envs", "seed"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.clean_updates is not None:
        cfg["learn"]["clean_updates"] = args.clean_updates
    fixed = args.fixed or ck.get("fixed", False)
    folder = args.out or (args.resume.parent if args.resume else
                          Path("runs")/f"{cfg['method']}_{'fixed' if fixed else 'dr'}_{cfg['seed']}"/args.stage)
    if (folder/"train.csv").exists() and not args.resume:
        parser.error(f"{folder} exists. Choose --out or --resume.")
    folder.mkdir(parents=True, exist_ok=True)
    return args, cfg, ck, fixed, folder


def main():
    args, cfg, ck, fixed, folder = parse()
    p, method = cfg["learn"], cfg["method"]
    adapting = args.stage == "adapt"
    keep = args.keep_updates or (ck.get("keep_updates", []) if args.resume else [])
    log = folder/"train.csv"
    fields = None
    if args.resume and log.exists():
        # Preserve the column layout when appending to an older run.
        with log.open(newline="") as f:
            fields = next(csv.reader(f), None)
        if fields and "active_return" not in fields:
            print("Resuming legacy CSV format. Use --out with a new directory to log diagnostics.")
    torch.manual_seed(cfg["seed"])
    env = Door(cfg, fixed)
    policy = Policy(cfg, env.dim, adapting).cuda()
    teacher = Oracle(cfg, env.dim).cuda()
    hist = History(env, p["history"] if adapting else 3, p["rollout"])
    if ck:
        teacher.load_state_dict(ck["teacher"])
        if args.source:
            missing, extra = policy.load_state_dict(ck["policy"], strict=False)
            assert not extra and all(k.startswith("adapt.") for k in missing)
        else:
            policy.load_state_dict(ck["policy"])
    if adapting:
        teacher.requires_grad_(False).eval()
        policy.actor.requires_grad_(False).eval()
        params = list(policy.adapt.parameters())
    else:
        params = list(policy.parameters()) + list(teacher.parameters())
    opt = torch.optim.Adam(params, lr=p["adapt_lr"] if adapting else p["lr"], eps=1e-5)
    steps = update = 0
    if args.resume:
        opt.load_state_dict(ck["opt"])
        steps, update = ck["steps"], ck["update"]
        env.restore(ck["env"])
        hist.i = 0
        hist.current().copy_(ck["history"])
        torch.cuda.set_rng_state(ck["cuda_rng"])
        torch.set_rng_state(ck["cpu_rng"])
    del ck
    if args.steps is not None or args.updates is not None:
        until_step = steps+args.steps if args.steps is not None else float("inf")
        until_update = update+args.updates if args.updates is not None else float("inf")
    else:
        until_step = p["adapt_steps"] if adapting else float("inf")
        until_update = float("inf") if adapting else p["clean_updates"]+p["noisy_updates"]
    print(f"{method} {args.stage} | {env.n} worlds | {env.dim} obs | {folder}", flush=True)
    start_new = not args.resume or env.t == env.horizon or bool(env.failed.all())
    torch.cuda.synchronize()
    start = last = perf_counter()
    base = last_steps = steps
    stats, rewards, episodes = [], [], []
    peak = 0
    while steps < until_step and update < until_update:
        noisy = adapting or update >= p["clean_updates"]
        if not adapting:
            opt.param_groups[0]["lr"] = p["fine_lr"] if noisy else p["lr"]
        if start_new or noisy != env.noisy:
            env.noisy = noisy
            hist.start(policy.normalize(env.reset()))
            for _ in range(env.settle):
                obs, _, _ = env.step(env.previous)
                hist.append(policy.normalize(obs))
            start_new = False
        count = min(p["rollout"], env.horizon-env.t)
        initial_return = env.returns.clone()
        data = rollout(env, hist, policy, teacher, adapting, count)
        env.check()
        rewards.append((env.returns-initial_return).mean()/count)
        stats.append(optimize(p, policy, teacher, hist, data, opt, adapting))
        steps += int(data[0].sum())
        update += 1
        if env.t == env.horizon or bool(env.failed.all()):
            episodes.append(env.metrics().mean(0))
            start_new = True

        end = steps >= until_step or update >= until_update
        saving = (end or update in keep or update % p["save_every"] == 0
                  or (not adapting and update == p["clean_updates"]))
        if saving or start_new or update % p["log_every"] == 0 or update == p["clean_updates"]:
            torch.cuda.synchronize()
            now = perf_counter()
            free, total = torch.cuda.mem_get_info()
            peak = max(peak, (total-free)/2**20)
            row = dict(update=update, steps=steps, noisy=int(noisy), reward=torch.stack(rewards).mean().item(),
                       sps=round((steps-last_steps)/(now-last)), run_sps=round((steps-base)/(now-start)),
                       gpu_mib=round(peak), torch_peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
            means = torch.stack(stats).mean(0).view(-1).tolist()
            row.update(zip(["mse"] if adapting else ["policy", "value", "kl"], means))
            values = torch.stack(episodes).mean(0).tolist() if episodes else []
            row.update(dict.fromkeys(METRICS, ""))
            row.update((key, val) for key, val in zip(METRICS, values) if not math.isnan(val))
            row["action_std"] = teacher.std().detach().mean().item()
            print(" ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in row.items() if v != ""), flush=True)
            with log.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields or row, extrasaction="ignore")
                if f.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
            stats.clear()
            rewards.clear()
            episodes.clear()
            last, last_steps = now, steps
        if saving:
            info = dict(cfg=cfg, method=method, steps=steps, update=update, fixed=fixed, policy=policy.state_dict())
            checkpoint = dict(**info, stage=args.stage, keep_updates=keep, teacher=teacher.state_dict(),
                              opt=opt.state_dict(), env=env.snapshot(), history=hist.current().clone(),
                              cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state())
            save(folder/"last.pt", checkpoint)
            if update in keep:
                save(folder/f"update_{update}.pt", checkpoint)
            if adapting or policy.reactive:
                save(folder/"deploy.pt", info)
            if not adapting and update == p["clean_updates"]:
                save(folder/"clean.pt", checkpoint)
            del checkpoint
    if steps > base:
        plot(folder, adapting)


if __name__ == "__main__":
    main()
