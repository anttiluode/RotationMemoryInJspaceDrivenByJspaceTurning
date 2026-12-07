"""Rotation memory in J-space, driven by J-space turning (P28-P30).

The frozen model reads a document in windows of W tokens that cannot see each other (attention is cut at
the window edge). A small memory beside the model watches the J-space at three floors, writes what it sees
every token, and sends a signal down into an early layer of the next windows. The language model never
changes. The question is what kind of memory carries something useful across the cut:

    adapter          no memory: the same downward path fed only by the current window (the control
                     every other condition is built on: [y_t, y_t - y_{t-1}] at each floor)
    where            + a drifting context  c = lam c + (1-lam) y          (where the thought has been)
    vector           + a delta-rule association matrix M (k x k)            (which state follows which)
    rotation         + the turning memory Om (k x k, skew) read as a two-sided sweep expm(+-theta Om) y
    wrong_planes     + the same Om turned in random planes (same angles; control)
    where+vector     where and vector together
    where+rotation   where and rotation together
  optional ablations (--conditions):
    rotation_noanchor   rotation without the landmark projector (the still words may be rotated)
    rotation_selfwrite  rotation that writes its own guess back as evidence (no encode/retrieve separation)

Every condition has exactly the same trained parameters (two paths: local + memory, each k-dim per floor,
through the fixed downward geometry). Memories are written only from the clean pass ("sensory" phase) and
read in the injected pass ("retrieval" phase).

The downward wire: frame coords (k) -> floor's hidden space (B_b F_b^T) -> Procrustes rotation R_b down to
the injection layer (0.25 depth). Output = g * v * |h_inj|, g = sigmoid(gate(rms(h_inj))), W starts at zero,
so at the start every condition is exactly the frozen windowed model.

    python rotmem.py --models Qwen/Qwen3-1.7B        # one model (RTX 3060: roughly 1-1.5 h, untimed)
    python rotmem.py                                 # all three models
    python rotmem.py --smoke                         # tiny random model on CPU: plumbing only
Writes runs/<model>/<condition>.json + _tok.npy, and appends the log to runs/rotmem_results.txt.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from rm.memory import (fit_oja, orthonormality_error, subspace_agreement, anchor_projector, wrong_planes,
                       write_states, read_vector, read_rotation)

MODELS = {"Qwen/Qwen3-1.7B": "Qwen3-1.7B", "HuggingFaceTB/SmolLM2-1.7B": "SmolLM2-1.7B",
          "allenai/OLMo-2-0425-1B": "OLMo-2-1B"}
CONDITIONS = ["adapter", "where", "vector", "rotation", "wrong_planes", "where+vector", "where+rotation"]
FLOORS = (0.40, 0.64, 0.89)      # early / middle / late workspace (the three floors in the video)
TAUS = (20.0, 100.0, 500.0)      # each floor's memory time constant in tokens (a long axis of scales)
MIN_SHARE = 0.05                 # a difference must be at least 5% of the window gap to count


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def layers_of(model):
    return model.model.layers


# ---------------------------------------------------------------------------------------------- the head
class Head(nn.Module):
    """Two paths, identical in every condition: local (the window's own J-states) and memory."""

    def __init__(self, cond, D, theta_scale, Q):
        super().__init__()
        nb, k, d = D.shape
        self.cond, self.nb, self.k = cond, nb, k
        self.register_buffer("D", D.float())
        self.register_buffer("theta_scale", theta_scale.float())
        self.register_buffer("Q", Q.float())
        self.W = nn.ParameterList([nn.Parameter(torch.zeros(nb, 3 * k, k)) for _ in range(2)])
        self.gate = nn.ModuleList([nn.Linear(d, 1) for _ in range(2)])
        for g in self.gate:
            nn.init.zeros_(g.weight)
            nn.init.zeros_(g.bias)
        self.log_theta = nn.Parameter(torch.zeros(nb))
        self.feats, self.last_gate = None, None

    def theta(self):
        return self.theta_scale * self.log_theta.exp()

    def features(self, Yhat, pos, C, M, Om):
        """Yhat (N,T,nb,k) unit clean states; pos (T,) position inside the window; states before each token."""
        prev = torch.roll(Yhat, 1, dims=1)
        vel = torch.where((pos > 0).view(1, -1, 1, 1), Yhat - prev, torch.zeros_like(Yhat))
        z = torch.zeros_like(Yhat)
        local = torch.cat([Yhat, vel, z], -1)
        c = self.cond
        if c == "adapter":
            mem = torch.zeros_like(local)
        elif c == "where":
            mem = torch.cat([C, z, z], -1)
        else:
            if "vector" in c:
                r = read_vector(M, Yhat)
            else:
                r = read_rotation(Om, Yhat, self.theta(), self.Q if c == "wrong_planes" else None)
            mem = torch.cat([C if c.startswith("where+") else z, r], -1)
        return local, mem

    def forward(self, recv):
        recv = recv.float()
        out, gs = 0.0, []
        for p, f in enumerate(self.feats):
            cvec = torch.einsum("ntbf,bfk->ntbk", f, self.W[p])
            v = torch.einsum("ntbk,bkd->ntd", cvec, self.D)
            g = torch.sigmoid(self.gate[p](rms(recv)))
            gs.append(g.detach().squeeze(-1))
            out = out + g * v * recv.norm(dim=-1, keepdim=True).detach()
        self.last_gate = gs
        return out


class Hook:
    def __init__(self, model, inj, head):
        self.layer, self.head, self.on, self.h = layers_of(model)[inj - 1], head, False, None

    def __enter__(self):
        def hook(_m, _i, out):
            if not self.on:
                return out
            h = out[0] if isinstance(out, tuple) else out
            h = h + self.head(h).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.h = self.layer.register_forward_hook(hook)
        return self

    def __exit__(self, *a):
        self.h.remove()


# ---------------------------------------------------------------------------------------------- setup
class World:
    """Everything fixed for one model: geometry, Oja frames, landmark projector, theta calibration."""

    def __init__(self, model, geo, floors, inj, a, Xoja, log, tag):
        self.model, self.floors, self.inj, self.W, self.skip = model, floors, inj, a.window, a.skip
        dev = next(model.parameters()).device
        self.dev = dev
        self.B = [b.to(dev) for b in geo["B"]]
        nb, k = len(floors), a.k
        self.lam = torch.tensor([math.exp(-1.0 / t) for t in a.taus])
        fpath = os.path.join(a.runs, tag, "frames.pt")
        if os.path.exists(fpath) and not a.smoke:
            st = torch.load(fpath)
            self.F, self.P, self.theta_scale = st["F"], st["P"], st["theta_scale"]
            log(f"[{tag}] loaded the Oja frames, landmark projectors and theta scale from {fpath}")
        else:
            Z = self.clean_z(Xoja, a.batch_docs)
            self.F = []
            for b in range(nb):
                D = (Z[b][:, 1:] - Z[b][:, :-1])[:, self.skip:].reshape(-1, Z[b].shape[-1])
                kb = min(k, D.shape[1] // 2)
                Fb = fit_oja(D, kb, epochs=a.oja_epochs, lr=a.oja_lr, seed=b)
                log(f"[{tag}] floor {floors[b]}: Oja frame k={kb} on {len(D):,} J-space changes; "
                    f"max |FF^T - I| = {orthonormality_error(Fb):.4f} (no re-orthonormalisation); "
                    f"agreement with the top-{kb} PCA subspace of the changes {subspace_agreement(Fb, D):.3f}")
                self.F.append(Fb)
            self.P = []
            for b in range(nb):
                A = geo["anchors"][b] @ geo["B"][b] @ self.F[b].T
                kept = float(A.pow(2).sum() / (geo["anchors"][b] @ geo["B"][b]).pow(2).sum())
                self.P.append(anchor_projector(A, a.anchor_rank))
                log(f"[{tag}] floor {floors[b]}: the still words keep {kept:.0%} of their J-space energy inside the "
                    f"change frame; {a.anchor_rank} landmark directions removed from the turning memory")
            self.P = torch.stack(self.P)
            Yh = F_.normalize(self.frame(Z), dim=-1)[:8]
            _, _, Om = write_states(Yh.to(dev), self.write_mask(Yh.shape[1]), self.lam, P=self.P.to(dev))
            sn = torch.linalg.matrix_norm(Om[:, self.W:].float(), ord=2)
            self.theta_scale = 1.0 / sn.flatten(0, 1).median(0).values.clamp_min(1e-4).cpu()
            log(f"[{tag}] turning memory spectral norm (median per floor): "
                f"{', '.join(f'{1 / float(s):.3f}' for s in self.theta_scale)}  -> theta starts at its inverse")
            os.makedirs(os.path.dirname(fpath), exist_ok=True)
            torch.save({"F": self.F, "P": self.P, "theta_scale": self.theta_scale}, fpath)
        self.Fd = [f.to(dev) for f in self.F]
        self.Pd = self.P.to(dev)
        D = torch.stack([self.F[b] @ geo["B"][b].T @ geo["R"][b] for b in range(nb)])
        self.D = D
        self.Q = wrong_planes(D.shape[1], nb)

    def write_mask(self, T):
        return (torch.arange(T) % self.W) >= self.skip

    def pos(self, T):
        return torch.arange(T, device=self.dev) % self.W

    @torch.no_grad()
    def clean_z(self, X, bs):
        """Per floor: J-space coordinates (N, T, K) of the windowed clean pass."""
        outs = [[] for _ in self.floors]
        for i in range(0, len(X), bs):
            x = X[i:i + bs].to(self.dev)
            N, T = x.shape
            hs = self.model.model(x.view(-1, self.W), output_hidden_states=True).hidden_states
            for b, l in enumerate(self.floors):
                z = rms(hs[l].float()) @ self.B[b]
                outs[b].append(z.view(N, T, -1).cpu())
        return [torch.cat(o) for o in outs]

    def frame(self, Z):
        return torch.stack([Z[b] @ self.F[b].T for b in range(len(self.floors))], 2)

    @torch.no_grad()
    def clean(self, x, want_loss=False):
        """x (N,T) -> Yhat (N,T,nb,k) and, if asked, the frozen windowed per-token losses (N,nc,W-1)."""
        N, T = x.shape
        xc = x.view(-1, self.W)
        out = (self.model if want_loss else self.model.model)(xc, output_hidden_states=True)
        Y = torch.stack([rms(out.hidden_states[l].float()) @ self.B[b] @ self.Fd[b].T
                         for b, l in enumerate(self.floors)], 2).view(N, T, len(self.floors), -1)
        loss = tok_loss(out.logits, xc).view(N, T // self.W, -1) if want_loss else None
        return F_.normalize(Y, dim=-1), loss

    def states(self, Yhat, cond, head):
        P = None if cond == "rotation_noanchor" else self.Pd
        sw = head.theta().detach() if cond == "rotation_selfwrite" else None
        return write_states(Yhat, self.write_mask(Yhat.shape[1]), self.lam, P=P, selfwrite_theta=sw)

    def prepare(self, head, Yhat):
        C, M, Om = self.states(Yhat, head.cond, head)
        N, T, nb, k = Yhat.shape
        local, mem = head.features(Yhat, self.pos(T), C, M, Om)
        head.feats = [f.reshape(N * T // self.W, self.W, nb, -1) for f in (local, mem)]


def tok_loss(logits, x):
    return F_.cross_entropy(logits[:, :-1].float().reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                            reduction="none").view(x.shape[0], -1)


# ---------------------------------------------------------------------------------------------- train / eval
def train(world, head, Xtr, cache, a, say):
    model = world.model
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rng = np.random.default_rng(a.seed)
    t0, run = time.time(), []
    with Hook(model, world.inj, head) as hk:
        for step in range(a.steps):
            idx = rng.choice(len(Xtr), a.batch_docs, replace=False)
            x = Xtr[torch.as_tensor(idx)].to(world.dev)
            miss = [j for j, i in enumerate(idx) if int(i) not in cache]
            if miss:
                hk.on = False
                Y, _ = world.clean(x[miss])
                for j, y in zip(miss, Y):
                    cache[int(idx[j])] = y.half().cpu()
            Yhat = torch.stack([cache[int(i)] for i in idx]).to(world.dev).float()
            world.prepare(head, Yhat)
            hk.on = True
            xc = x.view(-1, world.W)
            loss = tok_loss(model(xc).logits, xc).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            run.append(loss.item())
            if (step + 1) % a.log_every == 0 or step == a.steps - 1:
                gs = " ".join(f"{float(g.mean()):.3f}" for g in head.last_gate)
                th = " ".join(f"{float(t):.2f}" for t in head.log_theta.detach().exp())
                say(f"    {head.cond:18s} step {step + 1:5d}/{a.steps}  loss {np.mean(run[-a.log_every:]):.4f}  "
                    f"gates {gs}  theta x{th}  {time.time() - t0:.0f}s")


@torch.no_grad()
def evaluate(world, head, Xev, ecache, a):
    """Per-token losses (n, nc, W-1) with the head on."""
    out = []
    with Hook(world.model, world.inj, head) as hk:
        for i in range(0, len(Xev), a.batch_docs):
            x = Xev[i:i + a.batch_docs].to(world.dev)
            Yhat = torch.stack([ecache[j] for j in range(i, i + len(x))]).to(world.dev).float()
            world.prepare(head, Yhat)
            hk.on = True
            xc = x.view(-1, world.W)
            out.append(tok_loss(world.model(xc).logits, xc).view(len(x), -1, world.W - 1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def references(world, Xev, a):
    """Frozen windowed and frozen full-context losses at the same predicted tokens, plus the clean states."""
    win, full, ecache = [], [], {}
    W = world.W
    for i in range(0, len(Xev), a.batch_docs):
        x = Xev[i:i + a.batch_docs].to(world.dev)
        Y, lw = world.clean(x, want_loss=True)
        for j, y in enumerate(Y):
            ecache[i + j] = y.half().cpu()
        win.append(lw.cpu())
        lf = tok_loss(world.model(x).logits, x)                                   # predicts token p+1 at p
        N, T = x.shape
        lf = torch.cat([lf, torch.zeros(N, 1, device=lf.device)], 1).view(N, T // W, W)[:, :, :W - 1]
        full.append(lf.cpu())
    return torch.cat(win).numpy(), torch.cat(full).numpy(), ecache


# ---------------------------------------------------------------------------------------------- scoring
def per_article(tokl, art, chunks_from=1):
    """Mean loss over windows >= chunks_from, averaged within each article."""
    d = tokl[:, chunks_from:].reshape(len(tokl), -1).mean(1)
    arts = np.unique(art)
    return np.array([d[art == u].mean() for u in arts])


def boot_ci(d, rng, n=5000):
    b = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])


PREDICTIONS = [("P28", "vector", "rotation", "angles beat vectors: the rotation memory beats the delta-rule memory of the same size"),
               ("P29", "wrong_planes", "rotation", "the planes matter: rotation beats the same angles in random planes"),
               ("P30", "where", "where+rotation", "how adds to where: where+rotation beats where alone")]


def compare(res, win, full, art, say):
    rng = np.random.default_rng(0)
    gap = per_article(win, art) - per_article(full, art)
    G = float(gap.mean())
    lo, hi = boot_ci(gap, rng)
    say(f"     window gap (frozen windowed - frozen full context, windows 2+): {G:+.4f} nats/token [{lo:+.4f}, {hi:+.4f}]")
    pa = {c: per_article(r["tok"], art) for c, r in res.items()}
    base = pa.get("adapter")
    for c, v in pa.items():
        share = (base.mean() - v.mean()) / G if base is not None and G > 0 else float("nan")
        say(f"     {c:18s} {v.mean():.4f}   share of the window gap closed beyond the adapter: {share:+.1%}")
    say("     by position in the window (adapter - condition, nats/token; early positions are where the cut hurts):")
    W = win.shape[2] + 1
    bins = [(0, W // 8), (W // 8, W // 2), (W // 2, None)]
    for c, r in res.items():
        if c == "adapter" or "adapter" not in res:
            continue
        parts = []
        for b0, b1 in bins:
            dd = res["adapter"]["tok"][:, 1:, b0:b1].mean() - r["tok"][:, 1:, b0:b1].mean()
            parts.append(f"{b0}-{b1 or 'end'}: {dd:+.4f}")
        say(f"       {c:18s} " + "   ".join(parts))
    ok = {}
    for name, other, mine, text in PREDICTIONS:
        if other not in pa or mine not in pa:
            continue
        d = pa[other] - pa[mine]
        lo, hi = boot_ci(d, rng)
        passed = bool(G > 0 and lo > 0 and d.mean() >= MIN_SHARE * G)
        ok[name] = passed
        say(f"     {name} {other} - {mine}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] "
            f"(needs > 0 and >= {MIN_SHARE * G:.4f})  {'pass' if passed else 'no'}")
    if "where+vector" in pa and "where" in pa:
        d = pa["where"] - pa["where+vector"]
        lo, hi = boot_ci(d, rng)
        say(f"     (descriptive) where - where+vector: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    return ok


# ---------------------------------------------------------------------------------------------- per model
def run_model(mid, tag, a, say, smoke=None):
    out = os.path.join(a.runs, tag)
    os.makedirs(out, exist_ok=True)
    from rm.lens import find_or_build_jlens, geometry
    if smoke:
        model, tok, Xall, artall, word_ids, J = smoke
        Xoja, Xtr, Xev, art = Xall[:16], Xall[16:96], Xall[96:], artall[96:]
    else:
        from rm.model_io import load
        from rm.data import documents
        say(f"[{tag}] loading {mid}")
        model, tok = load(mid, a.device, a.dtype)
        word_ids = None
        J = find_or_build_jlens(model, tok, tag, a.runs, a.jlens if len(a.models.split(",")) == 1 else None,
                                a.jlens_contexts, say)
        X, _ = documents(tok, "train", a.oja_docs + a.train_docs, a.tokens, seed=1)
        Xoja, Xtr = X[:a.oja_docs], X[a.oja_docs:]
        Xev, art = documents(tok, "validation,test", a.eval_docs, a.tokens, seed=2, max_blocks=a.eval_blocks)
    L = len(layers_of(model))
    floors = [min(L - 1, max(1, round(f * L))) for f in a.floors]
    inj = max(1, round(a.inj * L))
    say(f"[{tag}] {L} layers; floors {floors} (time constants {a.taus} tokens) -> injection at h_{inj}; "
        f"window {a.window} tokens, documents of {a.tokens}; {len(Xtr)} training, {len(Xev)} held-out documents "
        f"from {len(np.unique(art.numpy()))} articles")
    geo = geometry(model, tok, J, floors, inj, a.K, a.words, a.still, say, tag, word_ids=word_ids)
    del J
    world = World(model, geo, floors, inj, a, Xoja, say, tag)
    rp = os.path.join(out, "references.npz")
    win, full, ecache = references(world, Xev, a)
    np.savez_compressed(rp, windowed=win, full=full, art=art.numpy())
    art = art.numpy()
    res, cache = {}, {}
    for cond in a.conditions.split(","):
        jp = os.path.join(out, f"{cond}.json")
        if os.path.exists(jp) and not a.smoke:
            res[cond] = json.load(open(jp))
            res[cond]["tok"] = np.load(os.path.join(out, f"{cond}_tok.npy"))
            say(f"  {cond}: already done, loaded")
            continue
        torch.manual_seed(a.seed)
        head = Head(cond, world.D, world.theta_scale, world.Q).to(world.dev)
        say(f"  {cond}: {sum(p.numel() for p in head.parameters()):,} trained parameters, {a.steps} steps")
        train(world, head, Xtr, cache, a, say)
        tokl = evaluate(world, head, Xev, ecache, a)
        wn = [[float(head.W[p][b].norm()) for b in range(len(floors))] for p in range(2)]
        r = {"loss": float(tokl[:, 1:].mean()), "theta": [float(t) for t in head.theta().detach()], "floors": floors,
             "inj": inj, "steps": a.steps, "W_norm_local": wn[0], "W_norm_memory": wn[1],
             "params": sum(p.numel() for p in head.parameters())}
        json.dump(r, open(jp, "w"), indent=1)
        np.save(os.path.join(out, f"{cond}_tok.npy"), tokl.astype(np.float32))
        r["tok"] = tokl
        res[cond] = r
        say(f"    held-out (windows 2+): frozen windowed {win[:, 1:].mean():.4f}   {cond} {r['loss']:.4f}   "
            f"full context {full[:, 1:].mean():.4f}   memory-path weight per floor "
            f"{' '.join(f'{w:.2f}' for w in wn[1])}")
    say(f"  {tag}:")
    ok = compare(res, win, full, art, say)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ok


def smoke_setup(T=64, n=128, arch="qwen3"):
    """Tiny random Qwen3 (or Llama); documents have a per-document 'topic' (a token subset) that persists
    across windows."""
    import transformers
    from rm.jlens import compute_jlens
    torch.manual_seed(0)
    Cfg, Model = {"qwen3": ("Qwen3Config", "Qwen3ForCausalLM"), "llama": ("LlamaConfig", "LlamaForCausalLM")}[arch]
    cfg = getattr(transformers, Cfg)(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=8,
                                     num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128,
                                     head_dim=8)
    model = getattr(transformers, Model)(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    g = np.random.default_rng(0)
    X = np.zeros((n, T), dtype=np.int64)
    for i in range(n):
        topic = g.choice(64, 8, replace=False)
        X[i] = np.where(g.random(T) < 0.7, g.choice(topic, T), g.integers(0, 64, T))
    X = torch.tensor(X)
    J = compute_jlens(model, [list(map(int, X[i, :24])) for i in range(4)], rows=8, skip=1, log=lambda s: None)
    return model, None, X, torch.arange(n), list(range(64)), J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--jlens", default=None, help="path to a cached J-lens .pt (one model only)")
    ap.add_argument("--jlens_contexts", type=int, default=8)
    ap.add_argument("--floors", type=float, nargs=3, default=FLOORS)
    ap.add_argument("--taus", type=float, nargs=3, default=TAUS)
    ap.add_argument("--inj", type=float, default=0.25)
    ap.add_argument("--K", type=int, default=256, help="J-space dimensions per floor")
    ap.add_argument("--k", type=int, default=32, help="Oja frame dimensions per floor")
    ap.add_argument("--words", type=int, default=4000)
    ap.add_argument("--still", type=int, default=200, help="landmark words")
    ap.add_argument("--anchor_rank", type=int, default=4)
    ap.add_argument("--oja_epochs", type=int, default=3)
    ap.add_argument("--oja_lr", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--skip", type=int, default=4, help="first positions of each window: attention sinks, never written")
    ap.add_argument("--oja_docs", type=int, default=64)
    ap.add_argument("--train_docs", type=int, default=2000)
    ap.add_argument("--eval_docs", type=int, default=240)
    ap.add_argument("--eval_blocks", type=int, default=3, help="max 1024-token blocks per held-out article")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch_docs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("Rotation memory in J-space, driven by J-space turning. Written before any real run:")
    for name, other, mine, text in PREDICTIONS:
        say(f"  {name}: {text}. Per-article bootstrap 95% interval of ({other} - {mine}) held-out loss on")
        say(f"       windows 2+ above 0, and the mean at least {MIN_SHARE:.0%} of the window gap; in two of three families.")
    if a.smoke:
        a.runs, a.window, a.tokens, a.K, a.k, a.still, a.skip = os.path.join(a.runs, "smoke"), 16, 64, 32, 8, 8, 1
        a.steps, a.batch_docs, a.log_every, a.device, a.dtype = 60, 4, 20, "cpu", "float32"
        say(f"  smoke: {run_model('smoke', 'smoke', a, say, smoke=smoke_setup())}")
        return
    n = {p[0]: 0 for p in PREDICTIONS}
    for mid in a.models.split(","):
        ok = run_model(mid, MODELS.get(mid, mid.split("/")[-1]), a, say)
        for k_, v in ok.items():
            n[k_] += v
    nm = len(a.models.split(","))
    say("  " + "   ".join(f"{k_} {'HOLDS' if v >= 2 else 'DOES NOT HOLD'} ({v})" for k_, v in n.items())
        + f"   [over {nm} model(s); the rule needs two of three]")
    os.makedirs(a.runs, exist_ok=True)
    open(os.path.join(a.runs, "rotmem_results.txt"), "a", encoding="utf-8").write("\n".join(lines) + "\n\n")


if __name__ == "__main__":
    main()
