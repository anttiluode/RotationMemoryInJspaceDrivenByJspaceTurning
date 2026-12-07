"""The memories, in pure torch (no model needed; tested in tests/test_memory.py).

Shapes: N documents, T tokens (the chunks of a document laid end to end in time), nb bands, k frame
dimensions. Y is the band's J-space state in its Oja frame, made unit length: Yhat (N, T, nb, k).

Slow  (learned once, then frozen):  the frame F_b (k x K), Oja's subspace rule on CHANGES of the
      J-space coordinates. Oja keeps F's rows orthonormal by itself (to first order), so the frame
      is a slowly turning rotation of the workspace: it turns toward the directions that change most.

Fast  (written every token, from the clean "sensory" pass only):
    where     c_t  = lam c + (1 - lam) y_t                          k numbers  (a drifting context)
    vector    M_t  = lam M + beta (y_t - M y_{t-1}) y_{t-1}^T        k*k        (delta rule: next from previous)
    rotation  Om_t = lam Om + (1 - lam) P (y_t y_{t-1}^T - y_{t-1} y_t^T) P      k*k, skew-symmetric
              each entry of the bivector is the signed area the thought swept in one plane, i.e. which
              plane it turned in, which way, and how far (|y_t ^ y_{t-1}| = sin of the turn).
              P = I - A A^T removes the landmark directions (the still words), so the memory may not
              rotate the landmarks.
Read  (at token t, from the state written through t-1 and the current y_t):
    rotation  G = expm(theta Om);  y+ = G y_t (one side),  y- = G^T y_t (other side)
              odd = (y+ - y-)/2,  even = (y+ + y-)/2 - y_t
    G is orthogonal, so reading can never inflate a norm.
"""
import torch


# ------------------------------------------------------------------------------------- Oja frame
def oja_step(F, D, lr):
    """One batched Oja subspace step. F (k, K) with near-orthonormal rows, D (n, K) inputs.
    dF = lr (Y D - Y Y^T F) / n,  Y = F D^T."""
    Y = F @ D.T
    return F + lr * (Y @ D - (Y @ Y.T) @ F) / D.shape[0]


def fit_oja(D, k, epochs=3, batch=256, lr=0.5, seed=0, min_steps=600):
    """Streams Oja's subspace rule over the rows of D (n, K). No re-orthonormalisation is applied:
    staying orthonormal is the rule's own normalisation (checked in tests and logged)."""
    g = torch.Generator().manual_seed(seed)
    D = D.float()
    K = D.shape[1]
    F, _ = torch.linalg.qr(torch.randn(K, k, generator=g))
    F = F.T.contiguous()
    step = lr / float(D.pow(2).sum(1).mean())
    epochs = max(epochs, -(-min_steps * batch // len(D)))
    for _ in range(epochs):
        perm = torch.randperm(len(D), generator=g)
        for i in range(0, len(D), batch):
            F = oja_step(F, D[perm[i:i + batch]], step)
    return F


def orthonormality_error(F):
    return float((F @ F.T - torch.eye(F.shape[0])).abs().max())


def subspace_agreement(F, D):
    """Mean cosine of the principal angles between span(F rows) and the top-k PCA subspace of D."""
    k = F.shape[0]
    C = (D.T.float() @ D.float()) / len(D)
    _, V = torch.linalg.eigh(C)
    P = V[:, -k:].T
    Q, _ = torch.linalg.qr(F.T)
    return float(torch.linalg.svdvals(Q.T @ P.T).mean())


# ------------------------------------------------------------------------------------- landmarks
def anchor_projector(A, r):
    """A (n, k): landmark (still-word) vectors in frame coordinates. Returns P = I - A_r A_r^T, the
    projector that removes A's top-r directions."""
    k = A.shape[1]
    if r <= 0:
        return torch.eye(k)
    _, _, Vt = torch.linalg.svd(A.float(), full_matrices=False)
    Ar = Vt[:r].T
    return torch.eye(k) - Ar @ Ar.T


def wrong_planes(k, nb, seed=0):
    """Fixed random orthogonal Q_b: Q Om Q^T turns by the same angles in random planes."""
    g = torch.Generator().manual_seed(seed + 1)
    return torch.stack([torch.linalg.qr(torch.randn(k, k, generator=g))[0] for _ in range(nb)])


# ------------------------------------------------------------------------------------- writing
@torch.no_grad()
def write_states(Yhat, write, lam, beta=0.5, P=None, selfwrite_theta=None):
    """Runs the three fast memories through time. Returns the states BEFORE each token (what a read
    at token t may use: written through t-1):
        c (N,T,nb,k)   M (N,T,nb,k,k)   Om (N,T,nb,k,k)
    write (T,) bool: tokens that write (the first positions of each chunk are attention sinks).
    lam (nb,): per-band decay.
    selfwrite_theta (nb,) or None: the Hasselmo ablation. When given, each write mixes the memory's
    own guess into the evidence, y_w = unit(y_t + expm(theta Om) y_{t-1}): recall is written back
    as if it had been seen."""
    N, T, nb, k = Yhat.shape
    dev, dt = Yhat.device, torch.float32
    lam = lam.to(dev, dt).view(1, nb, 1)
    lam2 = lam.unsqueeze(-1)
    c = torch.zeros(N, nb, k, device=dev, dtype=dt)
    M = torch.zeros(N, nb, k, k, device=dev, dtype=dt)
    Om = torch.zeros(N, nb, k, k, device=dev, dtype=dt)
    prev = None
    Cs = torch.empty(N, T, nb, k, device=dev, dtype=dt)
    Ms = torch.empty(N, T, nb, k, k, device=dev, dtype=dt)
    Os = torch.empty(N, T, nb, k, k, device=dev, dtype=dt)
    if P is not None:
        P = P.to(dev, dt)
    for t in range(T):
        Cs[:, t], Ms[:, t], Os[:, t] = c, M, Om
        if not bool(write[t]):
            continue
        y = Yhat[:, t].to(dt)
        if selfwrite_theta is not None and prev is not None:
            G = torch.linalg.matrix_exp(selfwrite_theta.to(dev, dt).view(1, nb, 1, 1) * Om)
            y = torch.nn.functional.normalize(y + (G @ prev.unsqueeze(-1)).squeeze(-1), dim=-1)
        c = lam * c + (1 - lam) * y
        if prev is not None:
            err = y - (M @ prev.unsqueeze(-1)).squeeze(-1)
            M = lam2 * M + beta * err.unsqueeze(-1) * prev.unsqueeze(-2)
            w = y.unsqueeze(-1) * prev.unsqueeze(-2)
            w = w - w.transpose(-1, -2)
            if P is not None:
                w = P @ w @ P
            Om = lam2 * Om + (1 - lam2) * w
        prev = y
    return Cs, Ms, Os


# ------------------------------------------------------------------------------------- reading
def read_vector(M, y):
    """[M y, M^T y]: what usually followed this state, and what usually led to it."""
    yv = y.unsqueeze(-1)
    return torch.cat([(M @ yv).squeeze(-1), (M.transpose(-1, -2) @ yv).squeeze(-1)], -1)


def read_rotation(Om, y, theta, Q=None):
    """The sweep: turn the current state both ways by the remembered turning. theta (nb,)."""
    if Q is not None:
        Om = Q @ Om @ Q.transpose(-1, -2)
    shape = Om.shape
    G = torch.linalg.matrix_exp((theta.view(*([1] * (Om.dim() - 3)), -1, 1, 1) * Om).reshape(-1, shape[-2], shape[-1]))
    G = G.view(shape)
    yv = y.unsqueeze(-1)
    yp = (G @ yv).squeeze(-1)
    ym = (G.transpose(-1, -2) @ yv).squeeze(-1)
    return torch.cat([(yp - ym) / 2, (yp + ym) / 2 - y], -1)
