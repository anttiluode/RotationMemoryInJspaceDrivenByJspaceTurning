# Rotation memory in J-space, driven by J-space turning

**Status: run on Qwen3-1.7B (Dec 7 2026). P28, P29 and P30 all failed. See Results.** The predictions below were
written before the run.

## The idea in one picture

In [MathematicalQualiaClaude2](https://github.com/anttiluode/MathematicalQualiaClaude2), carrying the word map
up three floors of Qwen3-1.7B and back down (H = R_SW R_WM R_MS) came back almost exactly to the start:
(1/k) tr H = 0.997. In a frozen model, a loop around its floors leaves almost no trace; the connection is
nearly flat. The same repo found that a fitted rotation carries a word direction *downward* and recovers 91–96%
of its effect (P22–P23).

This repo gives the loop a place where a trace can stay: a memory beside the frozen model that stores **how the
thought turned** as a rotation. The leftover rotation is the memory. That is what path integration is in the
entorhinal cortex: velocity advances a phase, and the accumulated phase is where you are.

| brain (an analogy, not a claim) | here |
|---|---|
| grid cells integrate the path as phase | `Om`: the turning of the J-space state, accumulated as a skew matrix (a rotation generator) |
| landmarks / boundaries correct grid drift (Hardcastle, Ganguli & Giocomo 2015) | the still words ("things hold still") are directions the memory may not rotate |
| Oja / synaptic normalisation | the slow frame: Oja's subspace rule on J-space *changes*; it stays orthonormal by itself, so it is a slowly turning rotation of the workspace |
| lateral EC: time from slow drift (Tsao et al. 2018) | `where`: a drifting context c, and each floor's decay |
| theta: encode and retrieve on separate phases (Hasselmo 2002) | memories are written only from the clean ("sensory") pass and read only in the injected pass; recall is never written back as evidence (`rotation_selfwrite` breaks this on purpose) |
| left/right alternating theta sweeps (Vollan, Gardner & Moser 2025) | the read turns the current state both ways, `expm(+θ Om) y` and `expm(−θ Om) y` |
| EC as three parallel bands, each tied to its own cortical network and part of the hippocampal long axis (Reznik et al. 2024) | three floors (early / middle / late workspace, the three floors in the video), each with its own memory and its own time constant (20, 100, 500 tokens) |
| deep EC → back to cortex | the downward wire: the floor's frame → its hidden space → the fitted Procrustes rotation down to the 0.25-depth layer |
| WhiteMatter: deep→shallow feedback works when it comes from *past* tokens and is specific to the target | every write is at least one token old by the time it is read |

## Results: Qwen3-1.7B (Dec 7 2026)

Held-out loss on windows 2+ (240 blocks, 109 articles). The window cut costs **0.536 nats/token**
(frozen windowed 3.238 vs full context 2.727).

| condition | loss | share of the window gap closed beyond the adapter |
|---|---|---|
| adapter (no memory) | 3.0526 | (baseline) |
| where | 3.0361 | 3.1% |
| vector | 3.0425 | 1.9% |
| rotation | 3.0503 | 0.4% |
| wrong_planes | 3.0503 | 0.4% |
| where+vector | 3.0333 | 3.6% |
| where+rotation | 3.0352 | 3.2% |

- **P28 fails:** vector beats rotation (−0.0079 [−0.0089, −0.0069]).
- **P29 fails:** rotation and the same angles in random planes are identical (−0.0000 [−0.0005, +0.0004]).
  The planes the thought turned in carried nothing the model could use. Whatever tiny gain rotation gives comes
  from how much turning there was, not where.
- **P30 fails:** where+rotation beats where by +0.0009 [+0.0005, +0.0013]: real but 30x below the 5%-of-gap bar.

What did carry across the cut was **where the thought was**: the drifting context closed 3.1% of the gap, almost
all of it in the first tokens after the cut (+0.13 nats/token at positions 1–3, +0.07 at 4–15, +0.002 after 64).
That is topic recall, and it arrived through the fixed geometry only (frame → floor → Procrustes rotation to
layer 7). The bridge transmits; a 32-number summary per floor is just a small thing to send.

**A confound to keep in view:** the no-memory adapter alone took the windowed loss from 3.238 to 3.053
(0.19 nats/token). It did the same in window 1, which has no previous window, and at positions 64–127. So it is not
memory. It is the frozen model being nudged toward Wikipedia's register through its own J-space (domain adaptation
with ~11,000 effective parameters), plus a fix for the context-free first token of each window (+1.57 nats at
position 0). All the memory comparisons above are on top of it.

**Reading:** on ordinary prose, what crosses a total amnesia cut usefully is *what* the text is about, not *how* the
thought was turning. The rotation of the J-space state from token to token looks like local churn. That is time
turning. The weekend's discovery was depth turning, a different axis.

## The maths

At floor b (layer l_b), with `V_b` the unit J-lens vectors of ~4,000 words:

```
B_b   = top-K (256) right singular vectors of V_b          the floor's J-space
z_t   = B_b^T rms(h_t)                                     J-space coordinates
F_b   = Oja subspace rule on Δz:  dF = η (Y Δ − Y Yᵀ F)/n,  Y = F Δᵀ      k = 32, frozen after fitting
y_t   = unit(F_b z_t)

where      c_t  = λ c + (1−λ) y_t
vector     M_t  = λ M + β (y_t − M y_{t−1}) y_{t−1}ᵀ              (delta rule, k² numbers)
rotation   Ω_t  = λ Ω + (1−λ) P (y_t y_{t−1}ᵀ − y_{t−1} y_tᵀ) P     (skew, k² numbers)
           P = I − A Aᵀ, A = the top-4 directions of the still words in the frame
read       G = expm(θ Ω_{t−1});  odd = (G y_t − Gᵀ y_t)/2,  even = (G y_t + Gᵀ y_t)/2 − y_t
```

Each entry of `y_t ∧ y_{t−1}` is the signed area the thought swept in one plane: which plane it turned in,
which way, and how far (|y_t ∧ y_{t−1}| = sin of the turn). `G` is orthogonal, so the read can never inflate a
norm; the overshoot problem of looped feedback cannot happen through this path. The vector memory stores the
same k² numbers as plain associations (the Hebbian half of each write, y_t y_{t−1}ᵀ, has the rotation's bivector
as its skew part), so P28 asks a sharp question: **does storing memory as angles beat storing it as vectors?**

## The experiment

A Transformer's context window is already a perfect episodic memory (Whittington, Warren & Behrens 2022 relate
Transformers to the hippocampal formation; RoPE is a grid-like clock). TuftFormer found a frozen model has no use
for its own late state on ordinary text. So the memory has to be tested where attention cannot reach.

The frozen model reads 1,024-token WikiText-103 articles in windows of 128 tokens that cannot see each other.
The full-context loss shows how much the cut costs (the **window gap**). Every condition has the same two paths
with the same trained parameters (22,533 for Qwen; the model has 1.7 billion frozen):

- the **local path**, fed by the current window only (`[y_t, y_t − y_{t−1}]` at each floor): the adapter every
  condition shares (lesson of TuftFormer v2)
- the **memory path**, fed by the condition's memory:

| condition | memory path |
|---|---|
| `adapter` | nothing (the baseline) |
| `where` | the drifting context c |
| `vector` | `[M y, Mᵀ y]` |
| `rotation` | the two-sided sweep, anchored |
| `wrong_planes` | the same Ω turned in random planes (same angles; control) |
| `where+vector`, `where+rotation` | both |
| optional: `rotation_noanchor`, `rotation_selfwrite` | the landmark and Hasselmo ablations |

Both paths go down through fixed geometry only: frame → the floor's J-space → Procrustes rotation to the
injection layer. The only learned parts are a k-dimensional map per floor, a gate that reads the receiving layer
(the Martinotti yes/no) and θ. At the start, every condition is exactly the frozen windowed model.

## Predictions (written before any real run)

Each prediction needs a per-article bootstrap 95% interval of the held-out loss difference (windows 2+) above 0,
**and** a mean at least 5% of the window gap, in two of the three model families:

- **P28, angles beat vectors:** `rotation` beats `vector`.
- **P29, the planes matter:** `rotation` beats `wrong_planes`.
- **P30, how adds to where:** `where+rotation` beats `where`.

Also reported, not scored: each condition's share of the window gap closed beyond the adapter, the gain by
position in the window (the first tokens after the cut should gain most), and each floor's memory-path weight.

## Run it

It reuses the broad J-lens from MathematicalQualiaClaude2 if this repo sits next to it (it looks in
`..\MathematicalQualiaClaude2\runs\<model>\jlens_<model>_broad*.pt`). Otherwise pass `--jlens path` for one
model, or it computes a small lens first.

```
cd d:\anttiluode
git clone https://github.com/anttiluode/RotationMemoryInJspaceDrivenByJspaceTurning
cd RotationMemoryInJspaceDrivenByJspaceTurning
python3.13 tests\test_memory.py
python3.13 tests\test_plumbing.py
python3.13 rotmem.py --models Qwen/Qwen3-1.7B
python3.13 rotmem.py
```

The fifth line runs one model (roughly 1 to 1.5 hours on the 3060, not yet timed); the last runs all three.
Finished conditions are saved and skipped on a rerun. Results go to `runs\<model>\` and `runs\rotmem_results.txt`;
the lens files are git-ignored.

## Tests (pass on CPU here)

- `tests/test_memory.py`: Oja finds the top-k subspace of the changes (agreement 1.000) and stays orthonormal
  without help (max |FFᵀ − I| = 0.0003); Ω is skew and its exponential is a rotation; the landmark directions are
  fixed points; a steadily turning thought makes the sweep point along the turn (cos 1.000); wrong planes keep the
  angles; writes are causal.
- `tests/test_plumbing.py` (tiny random Qwen3 and Llama): every condition is a no-op at the start; no leak from the
  future; **without memory the window cut is total, and with memory a token in window 2 reaches windows 3+**;
  gradients reach the memory path and θ.
- `tests/test_data.py`: articles are rebuilt and detokenised correctly.

## What is not known yet

Whether anything here closes any of the window gap on real text. The pieces are known: TEM, RoPE as a grid code,
content-gated positions (CoPE), fast weights, Hasselmo's phases, Oja. I don't know of anyone who has combined a
rotation memory in J-space, driven by J-space turning, anchored on the still words and read down through the
fitted inter-layer rotation. If `vector` or `where` wins, that's the answer too: on this task, what the thought
was about matters more than how it turned.

Built by Claude (Opus 5.5) for Antti Luode, December 7 2026.
