"""Synchronous finite-horizon worlds. Only observe() crosses the policy boundary."""
import math
import os

os.environ.setdefault("MJLAB_WARP_QUIET", "1")
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from scene import build, transmission, FINGERS, HALF_T, HALF_H, EDGE, GAP

METRICS = ("return", "grasp", "open", "knob_deg", "hinge_deg", "failed",
           "active_return", "r_reach", "r_knob", "r_hinge", "pen_action", "pen_change",
           "pinch_rate", "full_rate", "unlock_rate")


@wp.kernel
def collect(ncon: wp.array[int], world: wp.array[int], pair: wp.array[wp.vec2i],
            pos: wp.array[wp.vec3], frame: wp.array[wp.mat33], addr: wp.array2d[int],
            efc: wp.array2d[float], site: wp.array2d[wp.vec3], fingers: wp.array[int],
            rim: int, rho: float, forces: wp.array2d[wp.vec3], hits: wp.array2d[int]):
    # Elliptic condim=4. The first three constraint rows are forces on geom 1.
    k = wp.tid()
    if k >= ncon[0]:
        return
    a, b = pair[k][0], pair[k][1]
    if a != rim and b != rim:
        return
    i = fingers[b] if a == rim else fingers[a]
    w = world[k]
    if i < 0 or wp.length(pos[k] - site[w, i + 1]) > rho:
        return
    u, v, t = addr[k, 0], addr[k, 1], addr[k, 2]
    if u < 0 or v < 0 or t < 0 or t >= efc.shape[1]:
        return
    f = wp.vec3(efc[w, u], efc[w, v], efc[w, t]) @ frame[k]
    wp.atomic_add(forces, w, i, f if b == rim else -f)
    wp.atomic_add(hits, w, i, 1)


def encode(force, hits, kind, noise=None):
    """Cone features and matched signal ablations, before per-pad dropout."""
    x, y, z = force.unbind(-1)
    # Canonical +0 is important: atan2(+0, -0) returns pi.
    n, shear = z.clamp_min(0).abs(), torch.sqrt(x*x + y*y)
    alpha, phi = torch.atan2(shear, n), torch.atan2(y, x)
    direction = shear >= 1e-6
    if noise is not None:
        dn, da, dp = noise.unbind(-1)
        live = (shear + z.abs()) > 0
        n = (n + dn).clamp_min(0) * live
        alpha = (alpha + da).clamp(0, math.pi/2) * live
        phi = phi + dp
        # Perturb the shear in the same polar coordinates, preserving its
        # measured magnitude at grazing incidence (no tan(pi/2) singularity).
        s = force.norm(dim=-1) * alpha.sin()
        x, y = s * phi.cos(), s * phi.sin()
    if kind == "binary":
        return hits.float().unsqueeze(-1)
    if kind == "normal":
        return n.unsqueeze(-1)
    if kind == "shear":
        return torch.stack((x, y), -1)
    return torch.stack((n, alpha, phi.sin()*direction, phi.cos()*direction), -1)


FIELDS = ("body_pos", "body_mass", "body_ipos", "body_inertia", "body_subtreemass",
          "dof_invweight0", "body_invweight0", "actuator_acc0", "geom_pos", "geom_size",
          "geom_aabb", "geom_rbound", "geom_friction", "jnt_stiffness", "qpos_spring",
          "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


class Door:
    def __init__(self, cfg, fixed=False, noisy=False):
        if not torch.cuda.is_available():
            raise RuntimeError("MuJoCo Warp requires CUDA here. Check nvidia-smi and conda activate revo_tma.")
        torch.cuda.set_stream(torch.cuda.Stream())
        wp.config.log_level = wp.LOG_WARNING
        wp.init()
        wp.set_device("cuda:0")
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()))
        self.cfg, self.fixed, self.noisy = cfg, fixed, noisy
        self.n = n = cfg["envs"]
        self.kind = cfg["methods"][cfg["method"]][0]
        self.dim = 31 + dict(cone=16, binary=4, normal=4, shear=8, none=0)[self.kind]
        p = cfg["sim"]
        self.hz = p["control_hz"]
        self.substeps, rem = divmod(p["physics_hz"], self.hz)
        assert rem == 0
        self.settle = int(self.hz*p["settle"])
        self.horizon = int(self.hz*p["seconds"])
        self.release = math.radians(p["release_deg"])
        self.m = m = build(cfg)
        opts = MujocoCfg(timestep=m.opt.timestep, cone="elliptic", impratio=m.opt.impratio,
                         iterations=p["iterations"], ls_iterations=p["ls_iterations"])
        sc = SimulationCfg(mujoco=opts, nconmax=p["nconmax"], njmax=p["njmax"])
        self.sim = Simulation(n, sc, model=m)
        self.sim.expand_model_fields(FIELDS)
        self.model = {k: wp.to_torch(getattr(self.sim.wp_model, k)) for k in FIELDS}
        d = self.sim.wp_data
        self.d = d
        self.q, self.v, self.target = map(wp.to_torch, (d.qpos, d.qvel, d.ctrl))
        active, passive, drivers, ratios, speed = transmission(m)
        self.active, self.passive, self.drivers = (tensor(ids, torch.long) for ids in (active, passive, drivers))
        self.ratios, self.delta = tensor(ratios), tensor(speed / self.hz)
        self.delta = torch.minimum(self.delta, tensor(p["increment"]).repeat_interleave(6))
        self.jlo, self.jhi = tensor(m.jnt_range.T)
        self.travel = float(m.eq_data[-1, 1])
        self.lo, self.hi = tensor(m.actuator_ctrlrange.T)
        self.initial = tensor(p["initial"])
        self.sites = wp.to_torch(d.site_xpos)[:, 1:]
        self.rot = wp.to_torch(d.site_xmat)[:, 1:]
        self.rim = m.geom("rim").id
        self.center = wp.to_torch(d.geom_xpos)[:, self.rim]
        self.axis = wp.to_torch(d.geom_xmat)[:, self.rim, :, 0]
        pads = np.full(m.ngeom, -1, np.int32)
        for i, f in enumerate(FINGERS):
            assert m.site(f).id == i + 1
            for part in ("touch", "distal"):
                pads[m.geom_bodyid == m.body(f"right_{f}_{part}_link").id] = i
        self.pads = wp.array(pads, dtype=int)
        self.forces = wp.zeros((n, 4), dtype=wp.vec3)
        self.hits = wp.zeros((n, 4), dtype=int)
        self.sensor = s = cfg["sensor"]
        self.sigma = tensor([s["sigma_n"], s["sigma_alpha"], s["sigma_phi"]])
        self.filtered = torch.zeros_like(wp.to_torch(self.forces))
        self.previous = torch.zeros_like(self.target)
        self.peak = torch.zeros((n, 2), device="cuda")
        self.held = torch.zeros(n, device="cuda", dtype=torch.int32)
        self.grasp = torch.zeros(n, device="cuda", dtype=torch.bool)
        self.opened = torch.zeros_like(self.grasp)
        self.failed = torch.zeros_like(self.grasp)
        self.returns = torch.zeros(n, device="cuda")
        # Active return, five weighted components, three event counts and live steps.
        self.episode_sums = torch.zeros((n, 10), device="cuda")
        self.ncon, self.nefc = wp.to_torch(d.nacon), wp.to_torch(d.nefc)
        self.pairs = wp.to_torch(d.ncollision)
        self.overflow = torch.zeros((), dtype=torch.bool, device="cuda")
        self.rng = torch.Generator(device="cuda").manual_seed(cfg["seed"])
        self.srng = torch.Generator(device="cuda").manual_seed(cfg["seed"] + 1)

    def _domain(self):
        m, a, n = self.m, self.model, self.n

        def sample(key, *shape):
            nominal, low, high = self.cfg["domain"][key]
            values = torch.empty((n, *shape), device="cuda")
            return values.fill_(nominal) if self.fixed else values.uniform_(low, high, generator=self.rng)

        # The fixed base defines the observation frame. Vary the relative
        # translation/yaw of the entire fixture once, then lock it in place.
        pos = wp.to_torch(self.d.mocap_pos)[:, 0]
        quat = wp.to_torch(self.d.mocap_quat)[:, 0]
        pos[:] = tensor(m.body("frame").pos)
        pos[:, :2] += sample("base_xy", 2)
        pos[:, 2] += sample("height")
        yaw = sample("base_yaw")/2
        quat[:, 0], quat[:, 3] = yaw.cos(), yaw.sin()
        panel = m.body("panel").id
        lever, mass = sample("lever"), sample("mass")
        half = (lever+EDGE)/2
        a["body_pos"][:, panel, 1] = lever
        a["body_pos"][:, m.body("knob").id, 1] = -lever
        a["body_pos"][:, m.body("bolt").id, 1] = -lever-EDGE-GAP-self.cfg["sim"]["latch_overlap"]+.018
        a["body_mass"][:, panel] = mass
        a["body_ipos"][:, panel, 1] = -half
        a["body_inertia"][:, panel, 0] = mass*(half**2+HALF_H**2)/3
        a["body_inertia"][:, panel, 1] = mass*(HALF_T**2+HALF_H**2)/3
        a["body_inertia"][:, panel, 2] = mass*(HALF_T**2+half**2)/3
        a["geom_pos"][:, m.geom("post").id, 1] = lever+.022
        for name in ("wood", "top_rail", "bottom_rail"):
            g = m.geom(name).id
            a["geom_pos"][:, g, 1] = -half if name == "wood" else half-EDGE
            size = a["geom_size"][:, g]
            size[:, 1] = half if name == "wood" else half+.041
            a["geom_aabb"][:, g, 1] = size
            a["geom_rbound"][:, g] = size.norm(dim=1)

        r, ratio = sample("radius"), sample("ratio")
        self.radius = r
        g = self.rim
        a["geom_size"][:, g] = torch.stack((r*ratio, r, r), 1)
        a["geom_aabb"][:, g, 1] = a["geom_size"][:, g]
        a["geom_rbound"][:, g] = r
        slide, spin = sample("slide"), sample("spin")
        a["geom_friction"][:, g, 0] = slide
        a["geom_friction"][:, g, 1] = spin
        k, preload = sample("stiffness"), sample("preload")
        a["jnt_stiffness"][:, -2] = k
        a["qpos_spring"][:, -2] = -preload/k
        kp = tensor(m.actuator_gainprm[6:, 0])*sample("kp_scale", 6)
        kd = -tensor(m.actuator_biasprm[6:, 2])*sample("kd_scale", 6)
        effort = tensor(m.actuator_forcerange[6:, 1])*sample("effort_scale", 6)
        a["actuator_gainprm"][:, 6:, 0] = kp
        a["actuator_biasprm"][:, 6:, 1] = -kp
        a["actuator_biasprm"][:, 6:, 2] = -kd
        a["actuator_forcerange"][:, 6:] = torch.stack((-effort, effort), -1)
        self.properties = torch.stack((k, preload, slide, spin, mass, kp.mean(1), kd.mean(1),
                                       effort.mean(1), ratio, lever), 1)
        mjw.set_const(self.sim.wp_model, self.d)
        self.target[:] = (self.initial + sample("q_start", 12)).clamp(self.lo, self.hi)
        self.q[:, self.active] = self.target
        self.q[:, self.passive] = self.q[:, self.drivers]*self.ratios

    def _calibrate(self):
        s = self.sensor
        beta, low, high = s["beta"]
        self.beta = torch.full((self.n, 4, 1), beta, device="cuda")
        self.bias = torch.eye(3, device="cuda").expand(self.n, 4, 3, 3)
        if self.noisy:
            self.beta.uniform_(low, high, generator=self.srng)
            angles = torch.empty_like(self.filtered).uniform_(-s["frame_rad"], s["frame_rad"], generator=self.srng)
            a, b, c = angles.cos().unbind(-1)
            u, v, w = angles.sin().unbind(-1)
            self.bias = torch.stack((b*c, u*v*c-a*w, a*v*c+u*w, b*w, u*v*w+a*c,
                                     a*v*w-u*c, -v, u*b, a*b), -1).view(self.n, 4, 3, 3)
            self.ok = torch.rand(self.beta.shape, device="cuda", generator=self.srng) >= s["failure"]

    def reset(self):
        self.reset_rng = (self.rng.get_state(), self.srng.get_state())
        self.sim.reset()
        self._domain()
        self.start_q = self.q.clone()
        self._calibrate()
        self.t = 0
        for v in (self.previous, self.filtered, self.peak, self.held, self.grasp,
                  self.opened, self.returns, self.episode_sums, self.overflow, self.failed):
            v.zero_()
        self.sim.forward()
        return self.observe()

    def tactile(self):
        d, s = self.d, self.sensor
        c = d.contact
        self.forces.zero_()
        self.hits.zero_()
        wp.launch(collect, dim=d.naconmax, inputs=[
            d.nacon, c.worldid, c.geom, c.pos, c.frame, c.efc_address, d.efc.force, d.site_xpos,
            self.pads, self.rim, s["footprint"], self.forces, self.hits])
        self.contact = wp.to_torch(self.hits) > 0
        local = (wp.to_torch(self.forces).unsqueeze(-2) @ self.rot @ self.bias).squeeze(-2)
        self.raw = local
        self.filtered.lerp_(local.clamp(-s["cap"], s["cap"]), self.beta)
        force = self.filtered.masked_fill(self.filtered.norm(dim=-1, keepdim=True) <= s["dead"], 0)
        if self.kind == "none":
            return force[:, :0].flatten(1)
        noise = self.randn(force) * self.sigma if self.noisy else None
        features = encode(force, self.contact, self.kind, noise)
        if self.noisy:
            keep = torch.rand(self.beta.shape, device="cuda", generator=self.srng) >= s["dropout"]
            features *= keep & self.ok
        return features.flatten(1)

    def randn(self, t):
        return torch.randn(t.shape, device="cuda", generator=self.srng)

    def observe(self):
        q, center, axis, r = self.q[:, self.active], self.center, self.axis, self.radius
        if self.noisy:
            s = self.sensor
            q = q + self.randn(q)*s["sigma_q"]
            center = center + self.randn(center)*s["sigma_pos"]
            axis = torch.nn.functional.normalize(axis + self.randn(axis)*s["sigma_axis"], dim=1)
            r = r + self.randn(r)*s["sigma_radius"]
        return torch.cat((q, self.target, self.tactile(), center, axis, r[:, None]), 1)

    def privileged(self):
        return torch.cat((self.properties, self.q[:, -3:-1], self.v[:, -3:-1]), 1)

    def _reward(self, action):
        r = self.cfg["reward"]
        delta = self.sites - self.center[:, None]
        axial = (delta * self.axis[:, None]).sum(-1)
        radial = (delta - axial[..., None]*self.axis[:, None]).norm(dim=-1)
        dist = torch.sqrt(axial.square() + (radial-self.radius[:, None]).square())
        reach = r["reach"] * torch.exp(-dist/r["length"]).mean(1)
        opposing = self.contact[:, 1:].sum(1)
        full = self.contact[:, 0] & (opposing >= 2) & ~self.failed
        pinch = self.contact[:, 0] & (opposing == 1)
        gate = full.float() + r["eta"]*pinch
        hinge, knob = self.q[:, -3], self.q[:, -2]
        def progress(angle, key, i):
            return (angle.clamp_max(math.radians(r[key+"_cap_deg"])) - self.peak[:, i]).clamp_min(0)
        released = knob >= self.release
        r_knob = gate * r["knob"] * progress(knob, "knob", 1)
        r_hinge = gate * r["hinge"] * progress(hinge, "hinge", 0) * released
        self.peak.copy_(torch.where(self.failed[:, None], self.peak,
                                    torch.maximum(self.peak, self.q[:, -3:-1])))
        pen_action = r["action"]*action.square().sum(1)
        pen_change = r["change"]*(action-self.previous).square().sum(1)
        self.previous.copy_(action)
        self.held.add_(1).mul_(full)
        sustained = self.held >= self.hz
        self.grasp = (self.grasp | sustained) & ~self.failed
        self.opened = (self.opened | (sustained & (hinge > math.radians(15)))) & ~self.failed
        reward = (reach + (r_knob + r_hinge) - (pen_action + pen_change)).masked_fill(self.failed, 0)
        self.returns += reward
        # step() increments t before computing the reward. Keep settling in return only.
        if self.t > self.settle:
            terms = torch.stack((reward, reach, r_knob, r_hinge, pen_action, pen_change,
                                 pinch, full, released, ~self.failed), 1)
            self.episode_sums += terms.masked_fill_(self.failed[:, None], 0)
        return reward

    def step(self, action):
        action = torch.zeros_like(action) if self.t < self.settle else action.clamp(-1, 1)
        action = action.masked_fill(self.failed[:, None], 0)
        final = (self.target + self.delta*action).clamp(self.lo, self.hi)
        inc = (final-self.target)/self.substeps
        for _ in range(self.substeps):
            self.target.add_(inc)
            self.sim.step()
            self._monitor()
        self.target.copy_(final)
        self.sim.forward()  # align contacts, frames, measurements and progress at t+1
        self._monitor()
        self.t += 1
        obs = self.observe()
        self._safety()
        reward = self._reward(action)
        # Absorbing failures. Park only terminated worlds, never correct
        # joint errors in a live world. No new trial before the batch reset.
        dead = self.failed[:, None]
        self.q.copy_(torch.where(dead, self.start_q, self.q))
        self.v.masked_fill_(dead, 0)
        self.target.copy_(torch.where(dead, self.start_q[:, self.active], self.target))
        return obs, reward, self.t == self.horizon

    def _safety(self):
        p = self.cfg["sim"]
        coupling = self.q[:, self.passive] - self.ratios*self.q[:, self.drivers]
        limits = self.q - self.q.clamp(self.jlo, self.jhi)
        self.failed |= coupling.abs().amax(1) > p["safety_rad"]
        self.failed |= limits[:, :-1].abs().amax(1) > p["safety_rad"]
        self.failed |= (self.q[:, -1] - self.travel*self.q[:, -2]).abs() > p["safety_slide"]
        self.failed |= limits[:, -1].abs() > p["safety_slide"]

    def _monitor(self):
        self.overflow |= ((torch.maximum(self.pairs[0], self.ncon[0]) >= self.d.naconmax)
                          | (self.nefc.amax() >= self.d.njmax))

    def check(self):
        if self.overflow.item():
            raise RuntimeError("Warp contact/constraint capacity reached. Increase nconmax/njmax.")
        if not torch.isfinite(self.q).all() or not torch.isfinite(self.returns).all():
            raise FloatingPointError("Non-finite simulation state")

    def metrics(self):
        self.check()
        *totals, pinch, full, released, steps = self.episode_sums.unbind(1)
        steps = steps.clamp_min(1)
        return torch.stack((self.returns, self.grasp, self.opened,
                            self.peak[:, 1].rad2deg(), self.peak[:, 0].rad2deg(), self.failed,
                            *totals, pinch/steps, full/steps, released.clamp_max(1)), 1)

    def _state(self):
        return dict(q=self.q, v=self.v, target=self.target, warm=wp.to_torch(self.d.qacc_warmstart),
                    time=wp.to_torch(self.d.time), previous=self.previous, filtered=self.filtered,
                    peak=self.peak, held=self.held, grasp=self.grasp, opened=self.opened,
                    returns=self.returns, failed=self.failed, episode_sums=self.episode_sums)

    def snapshot(self):
        return dict(t=self.t, noisy=self.noisy, reset_rng=self.reset_rng,
                    noise_rng=self.srng.get_state(), state=self._state())

    def restore(self, saved):
        self.noisy = saved["noisy"]
        self.rng.set_state(saved["reset_rng"][0])
        self.srng.set_state(saved["reset_rng"][1])
        self.reset()  # regenerate the exact domain, calibration and failure mask
        self.srng.set_state(saved["noise_rng"])
        self.t = saved["t"]
        for key, dest in self._state().items():
            if key == "episode_sums" and key not in saved["state"]:
                # A legacy mid-episode checkpoint lacks the earlier components.
                if self.t > self.settle:
                    dest.fill_(float("nan"))
                continue
            dest.copy_(saved["state"][key])
