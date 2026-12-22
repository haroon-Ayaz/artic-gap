"""Shared policy, centralised value network and identity-aware GAE."""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from torch import nn

from artic_gap.marl.env import DIM, Approach, N
from artic_gap.marl.social import R


def net(d, k):
    return nn.Sequential(
        nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, k)
    )


def collect(task):
    mode, seed, scale, weights, seconds = task
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    policy = net(DIM, 7)
    policy.load_state_dict(weights)
    env = Approach(mode=mode, scale=scale, seconds=seconds)
    env.reset(seed)
    history = []
    with torch.inference_mode():
        while not env.done:
            ids = env.agents.copy()
            if not ids:
                env.step({})
                continue
            x, mask = env.padded()
            x = x[mask]
            probs = policy(torch.from_numpy(x)).softmax(-1).numpy()
            acts = (probs.cumsum(1) < rng.random((len(x), 1))).sum(1).clip(0, 6)
            log = np.log(probs[np.arange(len(x)), acts])
            global_state = np.concatenate([x.mean(0), x.max(0), [len(ids) / N]])
            _, rewards, term, trunc, _ = env.step(dict(zip(ids, acts)))
            for i, xi, a, lp in zip(ids, x, acts, log):
                history.append((i, xi, global_state, a, lp, rewards[i], term[i] or trunc[i]))
    env.close()
    return history


def advantages(history, values):
    out = np.empty(len(history), np.float32)
    future: dict[str, tuple[float, float]] = {}
    for k in reversed(range(len(history))):
        i, _, _, _, _, reward, done = history[k]
        v, gae = (0, 0) if done else future.get(i, (0, 0))
        out[k] = reward + R["gamma"] * (v + R["gae"] * gae) - values[k]
        future[i] = values[k], out[k]
    return out


def update(learner, episodes, device):
    policy, critic, opt = learner
    hist = [r for episode in episodes for r in episode]

    def tensor(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)

    _, x, g, a, old, reward, _ = zip(*hist)
    x = tensor(x)
    global_state = torch.cat((x, tensor(g)), 1)
    a = tensor(a).long()
    old = tensor(old)
    with torch.no_grad():
        value = critic(global_state).flatten()
        adv = tensor(advantages(hist, value.cpu().numpy()))
        target = value + adv
        adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    for epoch in range(6):
        for idx in torch.randperm(len(hist), device=device).split(1024):
            dist = torch.distributions.Categorical(logits=policy(x[idx]))
            ratio = (dist.log_prob(a[idx]) - old[idx]).exp()
            obj = torch.minimum(
                ratio * adv[idx], ratio.clamp(1 - R["clip"], 1 + R["clip"]) * adv[idx]
            )
            loss = (
                -obj.mean()
                + 0.5 * (critic(global_state[idx]).flatten() - target[idx]).square().mean()
                - R["entropy"] * dist.entropy().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*policy.parameters(), *critic.parameters()], 0.5)
            opt.step()
    return [len(hist), float(np.mean(reward)), float(loss.detach())]


def main():
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_float32_matmul_precision("high")
    jobs = {}
    for mode in ["self", "svo"]:
        for seed in [13, 29, 71]:
            torch.manual_seed(seed)
            actor = net(DIM, 7).to(device)
            critic = net(3 * DIM + 1, 1).to(device)
            jobs[mode, seed] = (
                actor,
                critic,
                torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=0.0004),
            )
    root = Path("data/models")
    root.mkdir(exist_ok=True)
    logs = []
    with ProcessPoolExecutor(
        max_workers=int(os.getenv("WORKERS", "12")), mp_context=get_context("spawn")
    ) as pool:
        for epoch in range(int(os.getenv("EPOCHS", "24"))):
            start = time.time()
            pending = {}
            for (mode, seed), (actor, _, _) in jobs.items():
                weights = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
                scale = 0.85 + min(epoch / 16, 1) * 1.45
                pending[mode, seed] = [
                    pool.submit(
                        collect, (mode, seed + 1000 * epoch + j, scale + 0.1 * j, weights, 180)
                    )
                    for j in range(2)
                ]
            for key, futures in pending.items():
                mode, seed = key
                stats = update(jobs[key], [f.result() for f in futures], device)
                logs.append(
                    dict(
                        epoch=epoch,
                        mode=mode,
                        seed=seed,
                        transitions=stats[0],
                        reward=stats[1],
                        loss=stats[2],
                    )
                )
                torch.save(jobs[key][0].state_dict(), root / f"{mode}-{seed}.pt")
            print(
                epoch,
                round(time.time() - start, 2),
                sum(x["transitions"] for x in logs),
                device,
                torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                flush=True,
            )
            Path("results/training.json").write_text(json.dumps(logs, indent=1))


if __name__ == "__main__":
    main()
