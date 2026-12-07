"""(Copied from anttiluode/MathematicalQualiaClaude2, mq/jlens.py.)

Context-averaged Jacobian lens for every layer of a frozen transformer.

J_l = E_{x,p} [ sum_{p' >= p} d h_{L,p'} / d h_{l,p} ]   (d x d)

h_l is the residual stream after l blocks (h_0 = token embeddings), h_L is the
output of the last block BEFORE the final norm. The J-lens vector of token t at
layer l is v_t = J_l^T u_t, i.e. in row form v_t = u_t @ J_l.

We build J_l row by row: putting the cotangent e_i on h_L at every position and
back-propagating gives, at h_{l,p}, sum_{p'} (d h_{L,p'}/d h_{l,p})^T e_i
(causality keeps only p' >= p). Averaging over p and over contexts gives row i
of J_l. One backward pass gives that row for ALL layers at once. A batch of
`rows` copies of the same context carries `rows` different e_i in parallel.

Cost: hidden_size / rows forward+backward passes per context.
Qwen3-1.7B (d=2048), rows=16, 8 contexts of ~64 tokens: ~1000 passes.
"""
import time
import torch

from .model_io import parts, out_tensor


CONTEXTS = [
    "The old fisherman pulled his boat onto the sand and sat for a while, watching the gulls argue over the morning catch while the tide slowly turned.",
    "To bake the bread, mix the flour with warm water and a little salt, knead it for ten minutes, and let the dough rise somewhere warm until it doubles.",
    "The committee voted to delay the bridge project after engineers found cracks in two of the supporting columns during the spring inspection.",
    "She tuned the guitar by ear, humming the low note until the string stopped beating against her voice, then played the song her father taught her.",
    "In the experiment, each mouse ran through a maze while the researchers recorded activity in the hippocampus and measured how quickly it found the reward.",
    "The train left the station late, crossed the frozen river, and climbed into the mountains where the snow had already covered the pine forests.",
    "If the function returns an empty list, the program should print a warning, close the file, and exit without changing any of the saved records.",
    "My grandmother kept a small garden behind the house with tomatoes, beans, and a rose bush that bloomed red every summer for forty years.",
    "The king sent messengers to every village, promising gold to anyone who could tell him why the river had turned dark and the birds had gone silent.",
    "Light from the distant star takes thousands of years to reach us, so the telescope shows the star as it was long before the first cities were built.",
    "After the match, the coach told the players that losing by one goal was painful, but their defense had been stronger than in any game this season.",
    "The doctor listened to the child's breathing, checked her temperature, and said that rest, water, and a few quiet days at home should be enough.",
]


# Added after Neon's audit (Dec 5 2026): the default set above is concrete physical
# scenes and contains 13 of the test-category words, all on the concrete/physical
# side. This set is abstract reasoning (law, logic, mathematics, ethics) and contains
# NO content word from any test category (checked in tests/test_contexts.py).
ABSTRACT_CONTEXTS = [
    "If a set contains every element that is larger than its own square, then the set is empty exactly when each element is at most one.",
    "The court held that a contract signed under pressure is void, since consent obtained through threat is not genuine consent.",
    "Philosophers disagree about whether moral duties exist independently of human attitudes or arise only from shared conventions.",
    "A function is continuous at a point when tiny changes in the input produce arbitrarily tiny changes in the output.",
    "Critics claim that the principle of charity requires us to read an opponent's position in its strongest possible form.",
    "Every prime larger than two is odd, so the sum of two such primes is always an even number.",
    "The committee's report found that the definition of fairness used in the study was vague and inconsistent across sections.",
    "Probability measures how strongly the available evidence supports a claim, and it changes as further evidence becomes available.",
    "An obligation that cannot be fulfilled is, on most accounts, no obligation at all, which is why impossible duties are rejected.",
    "The statement is true in every model of the axioms, yet no finite sequence of steps derives it from them.",
    "Identity over change remains puzzling: if every component of a system is replaced, it is unclear in what respect it remains the same system.",
    "Justice, on this account, consists in giving each person what is owed, though accounts differ about what is owed and to whom.",
]

CONTEXT_SETS = {"concrete": CONTEXTS, "abstract": ABSTRACT_CONTEXTS}


def context_ids(tok, n_contexts, context_set="concrete"):
    out = []
    for text in CONTEXT_SETS[context_set][:n_contexts]:
        ids = tok.encode(text, add_special_tokens=False)
        out.append(ids)
    return out


def compute_jlens(model, ctx_ids, rows=16, skip=2, log=print):
    """Returns J of shape (L, d, d), float32 on CPU. J[l] is the lens from h_l
    (h_0 = embeddings, h_l = output of block l) to h_L."""
    base, layers, emb, _, _ = parts(model)
    dev = next(model.parameters()).device
    L = len(layers)
    d = model.config.hidden_size
    J = torch.zeros(L, d, d, dtype=torch.float32, device=dev)
    outs = []
    hooks = [lay.register_forward_hook(lambda m, i, o: outs.append(out_tensor(o))) for lay in layers]
    n_pass = len(ctx_ids) * ((d + rows - 1) // rows)
    done, t0 = 0, time.time()
    try:
        for ids in ctx_ids:
            ids_t = torch.tensor([ids], device=dev)
            with torch.no_grad():
                e = emb(ids_t)
            T = e.shape[1]
            s = min(skip, T - 1)
            for i0 in range(0, d, rows):
                r = min(rows, d - i0)
                x = e.expand(r, T, d).clone().requires_grad_(True)
                outs.clear()
                base(inputs_embeds=x, use_cache=False)
                hs = [x] + outs[:-1]
                hL = outs[-1]
                idx = torch.arange(r, device=dev)
                loss = hL[idx, :, i0 + idx].float().sum()
                grads = torch.autograd.grad(loss, hs)
                for l, g in enumerate(grads):
                    J[l, i0:i0 + r, :] += g[:, s:, :].float().mean(1)
                done += 1
                if done % 50 == 0 or done == n_pass:
                    el = time.time() - t0
                    log(f"  jlens pass {done}/{n_pass}  elapsed {el/60:.1f} min  eta {el/done*(n_pass-done)/60:.1f} min")
    finally:
        for h in hooks:
            h.remove()
    J /= len(ctx_ids)
    return J.cpu()


def jlens_vectors(J, U, layers):
    """V_l = U @ J_l for the given layer indices. U: (N, d). Returns dict l -> (N, d)."""
    return {l: (U @ J[l].float()) for l in layers}
