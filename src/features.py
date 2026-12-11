"""Rasgos de estilo/puntuación por texto (independientes del vocabulario)."""
import re

import numpy as np
import pandas as pd

PUNCT = ["—", "–", "’", "'", "“", "”", '"', "…", ";", ":",
         "(", ")", "!", "?", ",", ".", "-", "/", "%"]
_SENT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"\w+(?:['’]\w+)?")


def style_features(texts) -> pd.DataFrame:
    rows = []
    for t in texts:
        words = _WORD.findall(t)
        nw = max(len(words), 1)
        nc = max(len(t), 1)
        sents = [s for s in _SENT.split(t) if s.strip()]
        slen = np.array([len(_WORD.findall(s)) for s in sents] or [0])
        wl = np.array([len(w) for w in words] or [0])
        lw = [w.lower() for w in words]
        r = {
            "log_chars": np.log1p(len(t)),
            "log_words": np.log1p(len(words)),
            "n_sents": len(sents),
            "sent_len_mean": slen.mean(),
            "sent_len_std": slen.std(),
            "sent_len_max": slen.max(),
            "word_len_mean": wl.mean(),
            "word_len_std": wl.std(),
            "long_word_ratio": float((wl >= 9).mean()),
            "ttr": len(set(lw)) / nw,
            "upper_ratio": sum(c.isupper() for c in t) / nc,
            "digit_ratio": sum(c.isdigit() for c in t) / nc,
            "non_ascii_ratio": sum(ord(c) > 127 for c in t) / nc,
            "capword_ratio": sum(w[0].isupper() for w in words) / nw,
        }
        for p in PUNCT:
            r[f"p_{ord(p[0])}_per_word"] = t.count(p) / nw
            r[f"p_{ord(p[0])}_any"] = float(p in t)
        rows.append(r)
    return pd.DataFrame(rows)
