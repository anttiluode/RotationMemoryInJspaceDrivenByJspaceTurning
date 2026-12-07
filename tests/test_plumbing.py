"""Plumbing checks on a tiny random model (CPU, under a minute):
  1. at initialisation every condition is exactly the frozen windowed model
  2. no leak from the future: changing token p changes no prediction at positions < p
  3. the window cut is real: with no memory (adapter), changing a token in window 1 changes nothing in
     windows 2+; with the rotation memory it does (the memory is the only bridge across the cut)
  4. gradients reach the memory path and theta
    python tests/test_plumbing.py              # tiny Qwen3
    ARCH=llama python tests/test_plumbing.py   # tiny Llama (the SmolLM2 / OLMo layout)
"""
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import rotmem  # noqa: E402
from rm.lens import geometry  # noqa: E402

model, _, X, _, word_ids, J = rotmem.smoke_setup(arch=os.environ.get("ARCH", "qwen3"))
a = SimpleNamespace(window=16, skip=1, k=8, taus=(20.0, 100.0, 500.0), runs="/tmp/rotmem_test", smoke=True,
                    batch_docs=4, oja_epochs=3, oja_lr=0.5, anchor_rank=2)
L = len(rotmem.layers_of(model))
floors, inj = [3, 5, 7], 2
geo = geometry(model, None, J, floors, inj, 32, 64, 8, lambda s: None, "t", word_ids=word_ids)
world = rotmem.World(model, geo, floors, inj, a, X[:16], lambda s: None, "t")
x = X[20:22]
W = a.window


def logits(head, x):
    Yhat, _ = world.clean(x)
    world.prepare(head, Yhat)
    with rotmem.Hook(model, inj, head) as hk:
        hk.on = True
        out = model(x.view(-1, W)).logits
    return out.view(len(x), -1, out.shape[-1])


# 1
frozen = model(x.view(-1, W)).logits.view(len(x), -1, 64)
for cond in rotmem.CONDITIONS + ["rotation_noanchor", "rotation_selfwrite"]:
    head = rotmem.Head(cond, world.D, world.theta_scale, world.Q)
    assert torch.allclose(logits(head, x), frozen, atol=1e-5), cond
print("1. every condition is a no-op at init: ok")


def randomised(cond):
    torch.manual_seed(1)
    head = rotmem.Head(cond, world.D, world.theta_scale, world.Q)
    with torch.no_grad():
        for w in head.W:
            w.normal_(0, 0.5)
    return head


# 2 and 3
p = W + 5                                    # a token in window 2 (index 1)
x2 = x.clone()
x2[:, p] = (x2[:, p] + 7) % 64
for cond in ["adapter", "rotation", "where+vector"]:
    head = randomised(cond)
    l1, l2 = logits(head, x), logits(head, x2)
    assert torch.allclose(l1[:, :p], l2[:, :p], atol=1e-5), f"{cond}: future leak"
    later = (l1[:, 2 * W:] - l2[:, 2 * W:]).abs().max()
    if cond == "adapter":
        assert later < 1e-5, f"adapter crossed the window cut ({later})"
    else:
        assert later > 1e-4, f"{cond}: the memory carries nothing across the cut ({later})"
print("2. no leak from the future: ok")
print("3. without memory the cut is total; with memory, window 2 reaches windows 3+: ok")

# 4
head = rotmem.Head("rotation", world.D, world.theta_scale, world.Q)
with torch.no_grad():
    head.W[1].normal_(0, 0.1)
Yhat, _ = world.clean(x)
world.prepare(head, Yhat)
with rotmem.Hook(model, inj, head) as hk:
    hk.on = True
    xc = x.view(-1, W)
    rotmem.tok_loss(model(xc).logits, xc).mean().backward()
assert head.W[1].grad.abs().sum() > 0 and head.log_theta.grad.abs().sum() > 0
print("4. gradients reach the memory path and theta: ok")
