"""Checks on the memories themselves (CPU, seconds):
  1. Oja's subspace rule finds the top-k subspace of the changes and stays orthonormal without help
  2. the turning memory is skew-symmetric, its exponential is a rotation (reads never inflate a norm)
  3. the landmark projector: the memory never rotates the landmark directions
  4. a consistent turn is remembered: after turning in one plane, the sweep points the way it was going
  5. wrong planes keep the angles (same spectrum) and change the planes
  6. writes are causal: the state before token t does not depend on tokens >= t
    python tests/test_memory.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rm.memory import (fit_oja, orthonormality_error, subspace_agreement, anchor_projector, wrong_planes,  # noqa: E402
                       write_states, read_rotation, read_vector)

torch.manual_seed(0)

# 1
K, k = 64, 8
basis, _ = torch.linalg.qr(torch.randn(K, K))
scales = torch.cat([torch.linspace(3, 2, k), torch.full((K - k,), 0.4)])
D = (torch.randn(20000, K) * scales) @ basis.T
F = fit_oja(D, k)
err, agr = orthonormality_error(F), subspace_agreement(F, D)
assert err < 0.05, err
assert agr > 0.98, agr
print(f"1. Oja: max |FF^T - I| = {err:.4f}, agreement with top-{k} PCA = {agr:.3f}: ok")

# 2
N, T, nb = 2, 50, 3
Y = torch.nn.functional.normalize(torch.randn(N, T, nb, k), dim=-1)
C, M, Om = write_states(Y, torch.ones(T, dtype=torch.bool), torch.tensor([0.9, 0.95, 0.99]))
assert torch.allclose(Om, -Om.transpose(-1, -2), atol=1e-6)
G = torch.linalg.matrix_exp(5.0 * Om[:, -1])
assert torch.allclose(G @ G.transpose(-1, -2), torch.eye(k).expand_as(G), atol=1e-4)
r = read_rotation(Om, Y, torch.full((nb,), 5.0))
yp = r[..., :k] + r[..., k:] + Y
assert torch.allclose(yp.norm(dim=-1), torch.ones(N, T, nb), atol=1e-4)
print("2. skew memory, orthogonal read, norm preserved: ok")

# 3
A = torch.randn(30, k)
P = anchor_projector(A, 2)
_, _, Vt = torch.linalg.svd(A, full_matrices=False)
a = Vt[:2].T
_, _, OmP = write_states(Y, torch.ones(T, dtype=torch.bool), torch.tensor([0.9, 0.95, 0.99]), P=P)
G = torch.linalg.matrix_exp(3.0 * OmP[:, -1])
assert torch.allclose(G @ a, a.expand(N, nb, k, 2), atol=1e-4)
print("3. landmark directions are fixed points of the remembered rotation: ok")

# 4
T = 40
ang = torch.arange(T) * 0.3
Yc = torch.zeros(1, T, 1, k)
Yc[0, :, 0, 0], Yc[0, :, 0, 1] = ang.cos(), ang.sin()
_, _, Omc = write_states(Yc, torch.ones(T, dtype=torch.bool), torch.tensor([0.95]))
t = T - 1
r = read_rotation(Omc[:, t:t + 1], Yc[:, t:t + 1], torch.tensor([1.0 / float(torch.linalg.matrix_norm(Omc[0, t, 0], ord=2))]))
odd = r[0, 0, 0, :k]
ahead = torch.tensor([-ang[t].sin(), ang[t].cos()])
cos = float(odd[:2] @ ahead / odd.norm())
assert cos > 0.99, cos
_, Mc, _ = write_states(Yc, torch.ones(T, dtype=torch.bool), torch.tensor([0.95]))
rv = read_vector(Mc[:, t:t + 1], Yc[:, t:t + 1])[0, 0, 0, :k]
nxt = torch.tensor([(ang[t] + 0.3).cos(), (ang[t] + 0.3).sin()])
cv = float(rv[:2] @ nxt / (rv.norm() + 1e-9))
assert cv > 0.9, cv
print(f"4. a turning thought: the sweep points along the turn (cos {cos:.3f}); "
      f"the delta rule also learns this one turn (cos with the next state {cv:.3f}): ok")

# 5
Q = wrong_planes(k, nb)
Om1 = Om[0, -1]
Om2 = Q @ Om1 @ Q.transpose(-1, -2)
e1 = torch.linalg.svdvals(Om1).sort().values
e2 = torch.linalg.svdvals(Om2).sort().values
assert torch.allclose(e1, e2, atol=1e-5)
assert (Om1 - Om2).abs().max() > 1e-3
print("5. wrong planes: same angles, different planes: ok")

# 6
Y2 = Y.clone()
Y2[:, 30:] = torch.nn.functional.normalize(torch.randn_like(Y2[:, 30:]), dim=-1)
outs1 = write_states(Y, torch.ones(50, dtype=torch.bool), torch.tensor([0.9, 0.95, 0.99]))
outs2 = write_states(Y2, torch.ones(50, dtype=torch.bool), torch.tensor([0.9, 0.95, 0.99]))
for s1, s2 in zip(outs1, outs2):
    assert torch.equal(s1[:, :31], s2[:, :31])
    assert not torch.equal(s1[:, 32:], s2[:, 32:])
print("6. causal writes: ok")
