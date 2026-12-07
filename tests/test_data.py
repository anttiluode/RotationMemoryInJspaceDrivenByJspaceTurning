"""Article rebuilding on fake WikiText lines (no download):
    python tests/test_data.py
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LINES = [" = Alpha = \n", " \n", " Alpha is a word @-@ like thing , it says . \n", " = = History = = \n",
         " Second paragraph ( with brackets ) . \n", " = Beta = \n", " Beta text 's here . \n", "\n"]
fake = types.ModuleType("datasets")
fake.load_dataset = lambda *a, split=None, **k: {"text": LINES}
sys.modules["datasets"] = fake

from rm.data import articles, documents  # noqa: E402

arts = list(articles("validation"))
assert arts == ["Alpha is a word-like thing, it says.\n\nSecond paragraph (with brackets).", "Beta text's here."], arts
print("1. articles split at titles, section headings dropped, detokenised: ok")


class Tok:
    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]


X, art = documents(Tok(), "validation", 10, 20, seed=0, max_blocks=2)
assert X.shape[1] == 20 and len(set(art.tolist())) <= 2
assert sum(art.tolist().count(i) for i in set(art.tolist())) == len(X)
print(f"2. documents: {len(X)} blocks of 20 tokens from {len(set(art.tolist()))} articles: ok")
