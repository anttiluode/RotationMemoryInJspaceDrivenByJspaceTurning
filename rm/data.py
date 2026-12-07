"""Whole WikiText-103 articles (the memory needs text that stays on one subject across windows).

Articles are rebuilt from the raw lines (' = Title = ' starts an article; section headings are dropped)
and detokenised with the standard rules (TuftFormer v1 showed the adapter otherwise learns
WikiText's ' @-@ ' artefacts). One document = the first T tokens of an article, plus further
T-token blocks of the same article if it is long enough; `art` records which article each block
came from, so the evaluation can bootstrap over articles, not blocks.
"""
import random
import re

import torch


def detok(s):
    """Undo WikiText-103's tokenisation (copied from TuftFormer v2)."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    for p in (",", ".", ":", ";", "!", "?", "'s", "n't", "'re", "'ve", "'m", "'ll", "'d"):
        s = s.replace(" " + p, p)
    s = re.sub(r"\(\s*([^\)]*?)\s*\)", r"(\1)", s)
    s = re.sub(r"\[\s*([^\]]*?)\s*\]", r"[\1]", s)
    s = re.sub(r'"\s*([^"]*?)\s*"', r'"\1"', s)
    return s.replace(" \n", "\n").replace("\n ", "\n")


_TITLE = re.compile(r"^ = [^=].* = $")
_HEAD = re.compile(r"^ = = .* = = $")


def articles(split):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
    cur = []
    for line in ds["text"]:
        s = line.rstrip("\n")
        if _TITLE.match(s):
            if cur:
                yield "\n\n".join(cur)
            cur = []
        elif _HEAD.match(s) or not s.strip():
            continue
        else:
            cur.append(detok(s.strip()))
    if cur:
        yield "\n\n".join(cur)


def documents(tok, splits, n, T, seed, max_blocks=1, skip_articles=0):
    """Up to n documents of exactly T tokens. Returns (X (n,T) long, art (n,) long)."""
    arts = [a for sp in splits.split(",") for a in articles(sp)]
    random.Random(seed).shuffle(arts)
    arts = arts[skip_articles:]
    X, A = [], []
    for ai, text in enumerate(arts):
        ids = tok.encode(text, add_special_tokens=False)
        for b in range(min(max_blocks, len(ids) // T)):
            X.append(ids[b * T:(b + 1) * T])
            A.append(ai)
            if len(X) >= n:
                return torch.tensor(X), torch.tensor(A)
    return torch.tensor(X), torch.tensor(A)
