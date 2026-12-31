"""Policy inputs are normalized using fixed scales, independent of episode physics."""
import math

import torch
from torch import nn


def mlp(dim, widths, out):
    layers = []
    for width in widths:
        layers.extend([nn.Linear(dim, width), nn.ELU()])
        dim = width
    layers.append(nn.Linear(dim, out))
    return nn.Sequential(*layers)


class History:
    """Keep H frames plus one rollout. Time windows are views until minibatching."""
    def __init__(self, env, h, length):
        self.h, self.length = h, length
        self.data = env.q.new_empty((env.n, h+length, env.dim))
        self.windows = self.data.unfold(1, h, 1).transpose(2, 3)

    def start(self, obs):
        self.data[:, :self.h] = obs.unsqueeze(1)
        self.i = 0

    def shift(self):
        self.data[:, :self.h].copy_(self.current().clone())
        self.i = 0

    def append(self, obs):
        if self.i == self.length:
            self.shift()
        self.data[:, self.h+self.i] = obs
        self.i += 1

    def current(self):
        return self.windows[:, self.i]

    def batch(self, index):
        n = self.data.shape[0]
        return self.windows[index % n, index // n]


class Adaptation(nn.Module):
    def __init__(self, dim, kind, params):
        super().__init__()
        width = params["temporal_width"]
        self.gru = kind == "gru"
        if self.gru:
            self.net = nn.GRU(dim, width, batch_first=True)
            size = width
        else:
            blocks = []
            length = params["history"]
            for k in (6, 6, 6, 3):
                blocks.extend([nn.Conv1d(dim, width, k, stride=2), nn.ELU()])
                dim, length = width, (length-k)//2 + 1
            self.net = nn.Sequential(*blocks, nn.Flatten())
            size = width * length
        self.head = nn.Linear(size, params["latent"])

    def forward(self, frames):
        if self.gru:
            features = self.net(frames)[1][-1]
        else:
            features = self.net(frames.transpose(1, 2))
        return self.head(features).tanh()


class Policy(nn.Module):
    """The entire deployment module. forward() accepts ordinary frames only."""
    def __init__(self, cfg, dim, adapted):
        super().__init__()
        p = cfg["learn"]
        signal, kind = cfg["methods"][cfg["method"]]
        self.reactive = kind == "none"
        self.adapt = Adaptation(dim, kind, p) if adapted and not self.reactive else None
        tactile = {"cone": [5, 1, 1, 1], "binary": [1], "normal": [5],
                   "shear": [3, 3], "none": []}[signal]*4
        offset = cfg["sim"]["initial"]*2 + [0]*len(tactile) + cfg["sim"]["center"] + [1, 0, 0, .0275]
        scale = [0.6]*24 + tactile + [.1, .1, .1, .5, .5, .5, .01]
        self.register_buffer("offset", torch.tensor(offset))
        self.register_buffer("scale", torch.tensor(scale))
        self.actor = mlp(3*dim + (0 if self.reactive else p["latent"]), p["actor"], 12)
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def normalize(self, obs):
        return ((obs-self.offset)/self.scale).clamp(-10, 10)

    def act(self, frames, z):
        x = frames[:, -3:].flatten(1)
        return self.actor(x if self.reactive else torch.cat((x, z), 1))

    def forward(self, frames):
        if self.reactive:
            return self.act(frames, None)
        if self.adapt is None:
            raise ValueError("Oracle requires explicit teacher. Use an adapted policy for deployment.")
        return self.act(frames, self.adapt(frames))


class Oracle(nn.Module):
    """Training-only privileged encoder, asymmetric value function and exploration."""
    def __init__(self, cfg, dim):
        super().__init__()
        p = cfg["learn"]
        self.encoder = None if cfg["method"] == "reactive" else mlp(14, p["privileged"], p["latent"])
        self.critic = mlp(dim*3+14+12, p["critic"], 1)
        self.log_std = nn.Parameter(torch.full((12,), math.log(p["std"])))
        self.register_buffer("center", torch.tensor([.8,.155,.95,.003,3,6,.09,1.5,.7,.175,0,0,0,0]))
        self.register_buffer("scale", torch.tensor([.7,.145,.55,.002,2,1.2,.018,.2,.3,.025,.5,.5,2,5]))

    def inputs(self, env):
        return ((env.privileged()-self.center)/self.scale).clamp(-10, 10)

    def latent(self, e):
        return None if self.encoder is None else self.encoder(e).tanh()

    def value(self, frames, e, vel):
        return self.critic(torch.cat((frames[:, -3:].flatten(1), e, vel), 1)).squeeze(1)

    def std(self):
        return self.log_std.clamp(-4, 0).exp()


def log_prob(action, mean, std):
    return (-.5*((action-mean)/std).square() - std.log() - .5*math.log(2*math.pi)).sum(1)


@torch.no_grad()
def rollout(env, hist, policy, teacher, adapting, count):
    hist.shift()
    data, valid = [], []
    for _ in range(count):
        valid.append(~env.failed)
        frames = hist.current()
        if adapting:
            # Student chooses the action. The teacher only labels this window.
            mean = policy(frames)
            data.append(teacher.latent(teacher.inputs(env)))
        else:
            priv = teacher.inputs(env)
            vel = (env.v[:, env.active]/4).clamp(-10, 10)
            mean = policy.act(frames, teacher.latent(priv))
            value = teacher.value(frames, priv, vel)
        std = teacher.std()
        raw = mean + std*torch.randn_like(mean)
        obs, reward, done = env.step(raw)
        if not adapting:
            data.append((priv, vel, raw, log_prob(raw, mean, std), reward, value))
        hist.append(policy.normalize(obs))
    valid = torch.stack(valid)
    if adapting:
        return (valid.flatten(), torch.cat(data))
    e, v, a, logp, rewards, values = (torch.stack(x) for x in zip(*data))
    # H is a true terminal of the paper's finite-horizon problem.
    bootstrap = torch.zeros_like(value) if done else teacher.value(
        hist.current(), teacher.inputs(env), (env.v[:, env.active]/4).clamp(-10, 10))
    bootstrap = bootstrap * ~env.failed
    p = env.cfg["learn"]
    adv = torch.empty_like(rewards)
    gae = 0
    for t in reversed(range(count)):
        delta = rewards[t] + p["gamma"]*bootstrap - values[t]
        gae = (delta + p["gamma"]*p["gae"]*gae) * valid[t]
        adv[t] = gae
        bootstrap = values[t]*valid[t]
    returns = adv+values
    std, mean_adv = torch.std_mean(adv[valid], unbiased=False)
    adv = (adv-mean_adv)/(std+1e-8)
    return tuple(x.flatten(0, 1) for x in (valid, e, v, a, logp, adv, returns))


def optimize(p, policy, teacher, hist, data, opt, adapting):
    ids = data[0].nonzero().flatten()
    size, data = len(ids), data[1:]
    if not size:
        raise RuntimeError("No live worlds. Check constraints and safety limits.")
    stats = []
    params = opt.param_groups[0]["params"]
    for _ in range(p["adapt_epochs"] if adapting else p["epochs"]):
        for idx in ids[torch.randperm(size, device="cuda")].split(p["batch"]):
            opt.zero_grad(set_to_none=True)
            if adapting:
                # cuDNN retains recurrent activations for all 100 steps.
                # Accumulate the exact same mean gradient before one Adam step.
                chunk = p.get("gru_chunk", 512) if policy.adapt.gru else len(idx)
                total = 0
                for sub in idx.split(chunk):
                    loss = (policy.adapt(hist.batch(sub)) - data[0][sub]).square().mean()
                    scaled = loss * (len(sub)/len(idx))
                    scaled.backward()
                    total = total + scaled.detach()
                stats.append(total)
            else:
                frames = hist.batch(idx)
                e, v, a, old, adv, returns = (x[idx] for x in data)
                mean = policy.act(frames, teacher.latent(e))
                std = teacher.std()
                diff = log_prob(a, mean, std)-old
                ratio = diff.exp()
                kl = (ratio - 1 - diff).mean()
                if kl.item() > p["target_kl"]*1.5:
                    if not stats:
                        raise RuntimeError("Initial PPO log probabilities do not match rollout")
                    return torch.stack(stats).mean(0)
                surr = torch.minimum(adv*ratio, adv*ratio.clamp(1-p["clip"], 1+p["clip"]))
                value_loss = (teacher.value(frames, e, v)-returns).square().mean()
                loss = -surr.mean() + p["value"]*value_loss - p["entropy"]*std.log().sum()
                stats.append(torch.stack((-surr.mean(), value_loss, kl)).detach())
                loss.backward()
            nn.utils.clip_grad_norm_(params, p["grad_norm"], error_if_nonfinite=True)
            opt.step()
    return torch.stack(stats).mean(0)
