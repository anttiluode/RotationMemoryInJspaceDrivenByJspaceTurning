"""(Copied from anttiluode/MathematicalQualiaClaude2, mq/model_io.py.)

Loading a causal LM and finding its parts (Qwen3 / Llama-style layout)."""
import torch


def load(model_id, device="cuda", dtype="bfloat16", random_init=False, seed=0):
    """random_init=True: same architecture and tokenizer, untrained weights
    (the control for 'is it in the trained weights or in the architecture')."""
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

    dt = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    if random_init:
        torch.manual_seed(seed)
        cfg = AutoConfig.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_config(cfg).to(dt)
    else:
        major = int(transformers.__version__.split(".")[0])
        kw = {"dtype": dt} if major >= 5 else {"torch_dtype": dt}
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def parts(model):
    """base model, decoder layers, input embedding, final norm, output head."""
    base = model.model
    return base, base.layers, model.get_input_embeddings(), base.norm, model.get_output_embeddings()


def out_tensor(o):
    return o[0] if isinstance(o, tuple) else o


def replace_out(o, new):
    return (new,) + tuple(o[1:]) if isinstance(o, tuple) else new


def readout_vectors(model, token_ids):
    """u_t: rows of the unembedding with the final RMSNorm gain folded in.
    logit_t = u_t . (h_L / rms(h_L)), so u_t is the readout direction on the
    PRE-norm last-block output h_L (Murphy & Brostow Sec. 3.1)."""
    _, _, _, norm, head = parts(model)
    W = head.weight[token_ids].float()
    g = norm.weight.float()
    return (W * g[None, :]).cpu()


def is_tied(model):
    _, _, emb, _, head = parts(model)
    return emb.weight.data_ptr() == head.weight.data_ptr() or bool(
        getattr(model.config, "tie_word_embeddings", False))


def pick_words(tok, n, minlen=3, maxlen=12):
    """Single-token lowercase ASCII words that start with a space, in id order
    (low id ~ earlier BPE merge ~ more common)."""
    ids, words, seen = [], [], set()
    for i in range(len(tok)):
        s = tok.decode([i])
        if not s.startswith(" "):
            continue
        w = s[1:]
        if not (minlen <= len(w) <= maxlen and w.isascii() and w.isalpha() and w.islower()):
            continue
        if w in seen:
            continue
        seen.add(w)
        ids.append(i)
        words.append(w)
        if len(ids) >= n:
            break
    return ids, words
