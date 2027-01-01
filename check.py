"""Small GPU regression checks, independent of training and playback."""
import math

import torch
import warp as wp

from env import Door, METRICS, encode, tensor
from policy import History, Oracle, Policy, optimize, rollout
from scene import config


def diagnostics(e):
    """Check active-only accounting with full, partial, absent and failed grasps."""
    e.reset()
    e.step(torch.zeros_like(e.target))
    assert not e.episode_sums.any()
    settled = e.returns.clone()
    e.t = e.settle + 1
    e.contact[:] = True
    e.contact[0, 2:] = False
    e.contact[1, 0] = False
    e.failed[2] = True
    e.q[:, -3] = .1
    e.q[:, -2] = e.release
    e.q[3, -2] = e.release / 2
    action = torch.full_like(e.target, .5)
    first = e._reward(action)
    e.contact[:] = True
    second = e._reward(action)  # No new peak, even for previously ungated progress.
    stats = dict(zip(METRICS, e.metrics().T, strict=True))
    r = e.cfg["reward"]
    gate = tensor([r["eta"], 0, 0, 1, 1])
    torch.testing.assert_close(stats["r_knob"][:5], r["knob"]*gate*e.q[:5, -2])
    torch.testing.assert_close(stats["r_hinge"][:5], r["hinge"]*.1*tensor([r["eta"], 0, 0, 0, 1]))
    torch.testing.assert_close(stats["pinch_rate"][:5], tensor([.5, 0, 0, 0, 0]))
    torch.testing.assert_close(stats["full_rate"][:5], tensor([.5, .5, 0, 1, 1]))
    torch.testing.assert_close(stats["unlock_rate"][:5], tensor([1, 1, 0, 0, 1]))
    torch.testing.assert_close(stats["pen_action"][:3], r["action"]*tensor([6, 6, 0]))
    torch.testing.assert_close(stats["pen_change"][:3], r["change"]*tensor([3, 3, 0]))
    net = stats["r_reach"] + stats["r_knob"] + stats["r_hinge"] - stats["pen_action"] - stats["pen_change"]
    torch.testing.assert_close(net, first + second)
    torch.testing.assert_close(stats["active_return"], net)
    torch.testing.assert_close(stats["return"], settled + net)
    assert not e.episode_sums[2].any()
    e.reset()
    assert not e.episode_sums.any()
    print("reward components and contact diagnostics ok")


def mechanism(cfg):
    e = Door(cfg, fixed=True)
    obs = e.reset()
    assert obs.shape == (e.n, 47) and e.privileged().shape == (e.n, 14)
    assert e.m.neq == 6 and e.m.nu == 12 and e.m.nq == 20
    assert not e.contact.any()
    # Bench loads on the door alone. No test loads exist in the training env.
    f = wp.to_torch(e.d.qfrc_applied)
    f[:, -3] = 1
    f[1:, -2] = .75
    for _ in range(round(.4/e.m.opt.timestep)):
        e.sim.step()
    locked, free = e.q[:2, -3].rad2deg().tolist()
    assert locked < 1 and free > 15
    assert e.q[1, -2] > e.release and e.q[1, -1] > cfg["sim"]["latch_overlap"]
    print(f"hinge locked={locked:.3f}° released={free:.3f}°")
    e.reset()
    assert not f.any()
    # Bring the test surface to the middle pad at rest, along its normal.
    normal = e.rot[:, 2, :, 2]
    size = e.model["geom_size"][:, e.rim]
    support = size.square()*normal/(size*normal).norm(dim=1, keepdim=True)
    wp.to_torch(e.d.mocap_pos)[:, 0] += e.sites[:, 2]+support-.001*normal-e.center
    e.sim.forward()
    e.observe()
    assert e.contact[:, 2].all() and (e.raw[:, 2, 2] > 0).all()
    assert e.filtered.abs().amax() <= e.sensor["cap"]
    print("middle pad (N)", e.raw[0, 2].tolist())
    e.reset()
    old = e.target.clone()
    e.step(torch.ones_like(old))
    assert torch.equal(old, e.target) and not e.filtered.any()
    e.t = e.settle
    e.step(torch.ones_like(old))
    assert ((e.target-old).abs() <= e.delta+1e-6).all()
    assert not e.failed.any()
    # Exercise nested metrics and peak gating without modifying the simulator.
    e.contact[:] = True
    e.q[:, -3] = math.radians(15)
    e.q[:, -2] = e.release
    e.held.fill_(e.hz-2)
    first = e._reward(e.previous)
    assert not e.grasp.any()
    second = e._reward(e.previous)
    assert e.grasp.all() and not e.opened.any() and (first > second).all()
    e.q[:, -3] += .001
    e._reward(e.previous)
    assert e.opened.all()
    force = tensor([[[3, 4, 5], [0., -0., -0.]]])
    cone = encode(force, None, "cone")
    torch.testing.assert_close(cone[0, 0], tensor([5, math.pi/4, .8, .6]))
    assert not cone[0, 1].any()
    diagnostics(e)


def methods(cfg):
    p = cfg["learn"]
    for method, (signal, mode) in cfg["methods"].items():
        cfg["method"] = method
        env = Door(cfg, noisy=True)
        teacher = Oracle(cfg, env.dim).cuda()
        model = Policy(cfg, env.dim, mode != "none").cuda()
        obs = env.reset()
        assert obs.shape[1] == 31 + {"none": 0, "binary": 4, "normal": 4, "shear": 8, "cone": 16}[signal]
        h = History(env, 3 if model.reactive else p["history"], 4)
        h.start(model.normalize(obs))
        assert torch.equal(h.current()[:, 0], h.current()[:, -1])
        env.t = env.settle
        params = list(model.adapt.parameters()) if model.adapt else [*model.parameters(), *teacher.parameters()]
        opt = torch.optim.Adam(params)
        student = model.adapt is not None
        data = rollout(env, h, model, teacher, student, 4)
        stats = optimize(p, model, teacher, h, data, opt, student)
        assert torch.isfinite(stats).all()
        assert not student or all(t.grad is None for t in [*model.actor.parameters(), *teacher.parameters()])
        env.check()
        print(method, env.dim, "ok")


if __name__ == "__main__":
    torch.manual_seed(42)
    cfg = config()
    cfg["envs"] = 8
    mechanism(cfg)
    methods(cfg)
