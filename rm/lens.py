"""The fixed geometry: J-space bases at the three floors, the still words, and the downward rotations.

For each band b at layer l_b (from the video: early workspace ~0.40 depth, middle ~0.64, late ~0.89):
    V_b   unit J-lens vectors of ~4,000 words at l_b:  v_w = unit(u_w J_l)
    B_b   (d, K)  the top-K right singular vectors of V_b: the subspace the lens reads at that floor
    z     = B_b^T rms(h_l)           the floor's J-space coordinates of a hidden state
    R_b   (d, d)  orthogonal Procrustes map from V_b to V_inj (rows), as in MathematicalQualiaClaude2's
          steer_transport.py, where carrying a word direction downward through R recovered 91-96%
          of its effect. This is the downward wire.
Still words: per word, the mean cosine of its own lens vector between consecutive layers from the
first to the last floor ("things hold still"). The stillest words are the landmarks.
"""
import glob
import os

import torch

from .jlens import compute_jlens, context_ids
from .model_io import readout_vectors, pick_words


def find_or_build_jlens(model, tok, tag, runs, jlens_arg, n_contexts, log):
    cands = [jlens_arg] if jlens_arg else []
    cands += sorted(glob.glob(os.path.join("..", "MathematicalQualiaClaude2", "runs", tag, f"jlens_{tag}_broad*.pt")))
    cands += sorted(glob.glob(os.path.join(runs, tag, f"jlens_{tag}_broad*.pt")))
    cands += sorted(glob.glob(os.path.join(runs, tag, f"jlens_{tag}_small*.pt")))
    for p in cands:
        if p and os.path.exists(p):
            log(f"[{tag}] J-lens: {p}")
            return torch.load(p, map_location="cpu").float()
    log(f"[{tag}] no cached J-lens found; computing a small one ({n_contexts} contexts). The broad lens from "
        f"MathematicalQualiaClaude2 is better: pass --jlens path\\to\\jlens_{tag}_broad_n32.pt")
    J = compute_jlens(model, context_ids(tok, n_contexts), rows=16, skip=2, log=log)
    os.makedirs(os.path.join(runs, tag), exist_ok=True)
    p = os.path.join(runs, tag, f"jlens_{tag}_small_n{n_contexts}.pt")
    torch.save(J.half(), p)
    log(f"[{tag}] saved {p}")
    return J


def procrustes(A, B):
    """Orthogonal R minimising |A R - B| (rows)."""
    U, _, Vt = torch.linalg.svd(A.T @ B)
    return U @ Vt


def geometry(model, tok, J, bands, inj, K, n_words, n_still, log, tag="", word_ids=None):
    ids, words = (word_ids, [str(i) for i in word_ids]) if word_ids is not None else pick_words(tok, n_words)
    U = readout_vectors(model, ids)
    unit = lambda X: torch.nn.functional.normalize(X, dim=1)  # noqa: E731
    lo, hi = min(bands), max(bands)
    V = {l: unit(U @ J[l]) for l in range(lo, hi + 1)}
    V[inj] = unit(U @ J[inj])
    still = torch.stack([(V[l] * V[l + 1]).sum(1) for l in range(lo, hi)], 1).mean(1)
    order = torch.argsort(still, descending=True)
    still_idx = order[:n_still]
    log(f"[{tag}] stillest words (landmarks): {', '.join(words[i] for i in still_idx[:20].tolist())}")
    log(f"[{tag}] most turning words:        {', '.join(words[i] for i in order[-20:].tolist())}")
    B, R = [], []
    for l in bands:
        _, S, Vt = torch.linalg.svd(V[l], full_matrices=False)
        Kb = min(K, Vt.shape[0])
        B.append(Vt[:Kb].T.contiguous())
        R.append(procrustes(V[l], V[inj]))
        fit = float((V[l] @ R[-1] * V[inj]).sum(1).mean())
        raw = float((V[l] * V[inj]).sum(1).mean())
        e = float(S[:Kb].pow(2).sum() / S.pow(2).sum())
        log(f"[{tag}] floor {l}: K={Kb} directions hold {e:.0%} of the lens energy; downward map {l}->{inj}: "
            f"mean cos raw {raw:.2f} -> rotated {fit:.2f}")
    anchors = [V[l][still_idx] for l in bands]
    return {"B": B, "R": R, "anchors": anchors, "still_words": [words[i] for i in still_idx.tolist()]}
