"""Ứng dụng Web Streamlit phân loại Tweet phản cảm (Chính trị Ấn Độ 2019)."""

from collections import Counter
import gzip
import html
import inspect
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import streamlit as st
from textblob import TextBlob
from wordfreq import zipf_frequency

try:
    import altair as alt
except ImportError:  # pragma: no cover
    alt = None

_STRETCH = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
TABLES_DIR = BASE_DIR / "assets" / "tables"
FIGURES_DIR = BASE_DIR / "assets" / "figures"

LEXICON_GROUPS = {
    "T1_gioi_tinh_miet_thi": [
        "bitch", "bitches", "slut", "sluts", "whore", "whores",
        "prostitute", "prostitutes", "harlot", "sexist", "misogynist", "misogyny",
    ],
    "T1_chung_toc_miet_thi": [
        "nigger", "nigga", "negro", "paki", "pakis", "chinky", "chink",
        "coolie", "gook", "racist",
    ],
    "T1_ton_giao_dang_cap_miet_thi": [
        "jihadi", "jihadis", "mullah", "mullahs", "kafir", "kafirs",
        "katua", "katuas", "chamar", "bhangi", "untouchable",
    ],
    "T2_anh_lang_ma": [
        "idiot", "idiots", "moron", "morons", "stupid", "dumb", "fool", "fools",
        "clown", "clowns", "liar", "liars", "scum", "trash", "pathetic", "shameless",
        "fuck", "fucking", "fucked", "fucker", "asshole", "bastard", "bastards",
        "bullshit", "shit", "crap", "illiterate", "blinded", "bigot", "coward", "cowards",
    ],
    "T2_hinglish_lang_ma": [
        "chor", "chors", "chutiya", "chutiyas", "harami", "kutta", "kutte",
        "kamine", "kamina", "gaddar", "deshdrohi", "lootera", "looteras",
        "namak haram", "nalayak", "bewakoof", "gadha", "pagal", "besharam",
    ],
    "T3_chinh_tri_long": [
        "bhakt", "bhakts", "andhbhakt", "andhbhakts", "sanghi", "sanghis",
        "sickular", "libtard", "libtards", "pappu", "feku", "godi",
        "presstitute", "presstitutes", "prestitute", "prestitutes",
        "bootlicker", "bootlickers", "chamcha", "chamchas", "lapdog", "lapdogs",
        "traitor", "traitors", "antinational", "anti-national",
        "fascist", "fascists", "dictator", "jumla", "chowkidar chor",
    ],
    "Ref_an_ninh_toi_pham": [
        "rape", "raped", "rapist", "terrorist", "terrorists", "jihad",
    ],
}

T1_KEYS = [
    "T1_gioi_tinh_miet_thi",
    "T1_chung_toc_miet_thi",
    "T1_ton_giao_dang_cap_miet_thi",
]
T2_KEYS = ["T2_anh_lang_ma", "T2_hinglish_lang_ma"]
T3_KEYS = ["T3_chinh_tri_long"]

_FORMAT_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u0900-\u0DFF]+")
_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")
_IDIOM_CHINK_RE = re.compile(
    r"\bchink\s+(?:in\s+)?(?:the\s+|his\s+|their\s+|its\s+)?armou?r\b",
    flags=re.IGNORECASE,
)
_WORD_TOK_RE = re.compile(r"(?u)\b\w\w+\b")
_CHAR_WS_RE = re.compile(r"\s\s+")

EXAMPLES = {
    "Tin tức": "india shoots down live satellite orbit joins elite group nations have such capability modi",
    "Chính sách": "demonetization damaged small businesses and youth still want jobs modi govt must answer",
    "Lăng mạ EN": "you idiots and morons keep barking lies shameless modi govt",
    "Hinglish": "pappu chutiya aur chowkidar chor hai sab milkar desh loot rahe hain",
    "Thù ghét": "pro pakistani jihadi mullahs and anti national traitors want break india",
}


def _compile_terms_regex(terms: list[str]) -> re.Pattern:
    escaped = [re.escape(t) for t in terms]
    return re.compile(r"(?<!\w)(?:" + "|".join(escaped) + r")(?!\w)", flags=re.IGNORECASE)


_GROUP_REGEXES = {k: _compile_terms_regex(v) for k, v in LEXICON_GROUPS.items()}


def clean_text_for_model(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or "")).lower()
    s = _FORMAT_RE.sub("", s)
    s = _SCRIPT_RE.sub(" ", s)
    s = _PUNCT_RE.sub(" ", s)
    s = _SPACE_RE.sub(" ", s).strip()
    return s


def compute_english_ratio(text_model: str) -> float:
    tokens = [w for w in text_model.split() if w.isalpha()]
    if not tokens:
        return 0.0
    en_cnt = sum(1 for w in tokens if zipf_frequency(w, "en") > 0)
    return float(en_cnt / len(tokens))


def extract_single_tweet_features(raw_text: str) -> dict:
    text_model = clean_text_for_model(raw_text)
    text_for_t1 = _IDIOM_CHINK_RE.sub(" ", text_model)
    words = text_model.split()
    n_words = len(words)
    english_ratio = compute_english_ratio(text_model)
    tb_polarity = float(TextBlob(text_model).sentiment.polarity) if text_model else 0.0

    matched = {}
    for gname, rx in _GROUP_REGEXES.items():
        target_str = text_for_t1 if gname == "T1_chung_toc_miet_thi" else text_model
        matched[gname] = sorted(set(m.lower() for m in rx.findall(target_str)))

    t1_hits = sorted({w for k in T1_KEYS for w in matched[k]})
    t2_hits = sorted({w for k in T2_KEYS for w in matched[k]})
    t3_hits = sorted({w for k in T3_KEYS for w in matched[k]})
    ref_hits = matched["Ref_an_ninh_toi_pham"]

    has_protected_hate = int(len(t1_hits) > 0)
    has_personal_insult = int(len(t2_hits) > 0)
    has_political_slang = int(len(t3_hits) > 0)
    is_hinglish = int(english_ratio < 0.7) if n_words > 0 else 0
    is_negative_sentiment = int(tb_polarity < 0.0)

    reasons = []
    if has_protected_hate:
        reasons.append(f"Co tu miet thi nhom duoc bao ve ({', '.join(t1_hits)})")
    if has_personal_insult:
        reasons.append(f"Co tu lang ma / tuc tiu ca nhan ({', '.join(t2_hits)})")
    if has_political_slang:
        reasons.append(f"Co tu long / chup mu chinh tri An Do ({', '.join(t3_hits)})")
    if is_hinglish:
        reasons.append(f"Pha tron tieng Hindi/Hinglish (ty le tu tieng Anh = {english_ratio:.2f})")
    if is_negative_sentiment:
        reasons.append(f"Cam xuc tieu cuc (TextBlob polarity = {tb_polarity:.2f})")
    if not reasons:
        reasons.append("Khong phat hien tu khoa lang ma/thu ghet hay dau hieu cam xuc tieu cuc.")

    return {
        "text_model": text_model,
        "n_words": n_words,
        "english_ratio": round(english_ratio, 4),
        "tb_polarity": round(tb_polarity, 4),
        "has_protected_hate": has_protected_hate,
        "has_political_slang": has_political_slang,
        "has_personal_insult": has_personal_insult,
        "is_hinglish": is_hinglish,
        "is_negative_sentiment": is_negative_sentiment,
        "t1_hits": t1_hits,
        "t2_hits": t2_hits,
        "t3_hits": t3_hits,
        "ref_hits": ref_hits,
        "explanation_vi": " | ".join(reasons),
    }


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@st.cache_resource
def load_artifacts() -> dict:
    with gzip.open(MODEL_DIR / "model_meta.json.gz", "rt", encoding="utf-8") as f:
        meta = json.load(f)
    arr = np.load(MODEL_DIR / "model_arrays.npz")

    n_w = int(meta["n_w"])
    n_c = int(meta["n_c"])
    n_aux = len(meta["aux_cols"])
    coef_full = np.zeros(n_w + n_c + n_aux, dtype=np.float64)
    coef_full[arr["coef_idx"]] = arr["coef_val"].astype(np.float64)

    return {
        "model_name": meta["model_name"],
        "threshold": float(meta["threshold"]),
        "aux_cols": meta["aux_cols"],
        "aux_scale": float(meta["aux_scale"]),
        "intercept": float(meta["intercept"]),
        "cal_coef": float(meta["cal_coef"]),
        "cal_intercept": float(meta["cal_intercept"]),
        "stop_words": set(meta["stop_words"]),
        "w_idx": {term: i for i, term in enumerate(meta["w_vocab"])},
        "c_idx": {term: i for i, term in enumerate(meta["c_vocab"])},
        "w_idf": arr["w_idf"].astype(np.float64),
        "c_idf": arr["c_idf"].astype(np.float64),
        "coef_w": coef_full[:n_w],
        "coef_c": coef_full[n_w : n_w + n_c],
        "coef_aux": coef_full[n_w + n_c :],
    }


def score_single_pure(text_model: str, feat: dict, art: dict) -> float:
    lower_txt = text_model.lower()

    tokens = [t for t in _WORD_TOK_RE.findall(lower_txt) if t not in art["stop_words"]]
    ngrams_w = list(tokens)
    if len(tokens) >= 2:
        ngrams_w.extend(f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1))

    w_counts = Counter(ngrams_w)
    w_idx = art["w_idx"]
    w_idf = art["w_idf"]
    coef_w = art["coef_w"]
    dot_w = 0.0
    norm_sq_w = 0.0
    for term, tf in w_counts.items():
        idx = w_idx.get(term)
        if idx is not None:
            val = (1.0 + math.log(tf)) * w_idf[idx]
            norm_sq_w += val * val
            dot_w += val * coef_w[idx]
    if norm_sq_w > 0.0:
        dot_w /= math.sqrt(norm_sq_w)

    c_clean = _CHAR_WS_RE.sub(" ", lower_txt)
    ngrams_c = []
    for word in c_clean.split():
        padded = f" {word} "
        lw = len(padded)
        for n in (3, 4):
            if lw >= n:
                ngrams_c.extend(padded[i : i + n] for i in range(lw - n + 1))

    c_counts = Counter(ngrams_c)
    c_idx = art["c_idx"]
    c_idf = art["c_idf"]
    coef_c = art["coef_c"]
    dot_c = 0.0
    norm_sq_c = 0.0
    for term, tf in c_counts.items():
        idx = c_idx.get(term)
        if idx is not None:
            val = (1.0 + math.log(tf)) * c_idf[idx]
            norm_sq_c += val * val
            dot_c += val * coef_c[idx]
    if norm_sq_c > 0.0:
        dot_c /= math.sqrt(norm_sq_c)

    aux_scale = art["aux_scale"]
    coef_aux = art["coef_aux"]
    dot_aux = sum(float(feat[col]) * aux_scale * coef_aux[k] for k, col in enumerate(art["aux_cols"]))

    raw_prob = _sigmoid(art["intercept"] + dot_w + dot_c + dot_aux)
    p_clip = min(max(raw_prob, 1e-6), 1.0 - 1e-6)
    cal_in = math.log(p_clip / (1.0 - p_clip))
    return _sigmoid(art["cal_coef"] * cal_in + art["cal_intercept"])


def predict_texts(raw_texts: list[str], art: dict, threshold: float) -> pd.DataFrame:
    feats = [extract_single_tweet_features(t) for t in raw_texts]
    probs = [score_single_pure(f["text_model"], f, art) for f in feats]
    preds = [int(p >= threshold) for p in probs]

    feat_df = pd.DataFrame(feats)
    feat_df.insert(0, "van_ban_goc", raw_texts)
    feat_df.insert(1, "du_doan_is_offensive", preds)
    feat_df.insert(2, "xac_suat_phan_cam", np.round(probs, 4))
    return feat_df


# ---------------------------------------------------------------------------
# Editorial UI System (Warm Stone + Obsidian + Brass + Vermilion / Pine)
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #f5f3ef;
  --sidebar: #eae6de;
  --paper: #ffffff;
  --obsidian: #16191d;
  --obsidian-hover: #282d35;
  --brass: #c59b52;
  --terracotta: #9a3412;

  --ink: #16191d;
  --muted: #5c5852;
  --line: #ddd7cc;
  --line-soft: #ebe6dc;

  --danger: #b42318;
  --danger-tint: #fcf3f2;
  --orange: #c2410c;
  --safe: #166534;
  --safe-tint: #f2f7f4;
  --ochre: #a16207;
  --slate: #475569;

  --r: 4px;
}

html, body, [class*="css"], .stApp {
  font-family: 'Manrope', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: var(--ink);
  background-color: var(--bg);
}

code, pre, .mono {
  font-family: 'JetBrains Mono', monospace !important;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: rgba(245, 243, 239, 0.9);
  backdrop-filter: blur(6px);
  border-bottom: 1px solid var(--line);
}

.block-container {
  max-width: 1180px;
  padding-top: 2.4rem;
  padding-bottom: 2.8rem;
}

/* Sidebar: clean stone rail, zero boxed cards */
section[data-testid="stSidebar"] {
  background-color: var(--sidebar);
  border-right: 1px solid #d5cfc4;
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.4rem;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  padding: 0.25rem 0.4rem;
  font-size: 0.78rem;
  min-height: 2.15rem;
}

/* Editorial tabs */
div[data-testid="stTabs"] [role="tab"] {
  font-family: 'Manrope', sans-serif;
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--muted);
  padding: 0.6rem 1.05rem;
  border-radius: var(--r) var(--r) 0 0;
  transition: color 150ms ease, background-color 150ms ease;
}
div[data-testid="stTabs"] [role="tab"]:hover {
  color: var(--ink);
  background-color: rgba(22, 25, 29, 0.04);
}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--ink);
  font-weight: 800;
}
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
  background-color: var(--terracotta);
  height: 2.5px;
}
div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
  border-bottom: 1px solid var(--line);
  gap: 0.2rem;
  margin-bottom: 1rem;
}

/* Crisp architectural buttons */
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
  font-family: 'Manrope', sans-serif;
  font-weight: 600;
  font-size: 0.84rem;
  border-radius: var(--r);
  min-height: 2.35rem;
  transition: transform 140ms ease, border-color 140ms ease, background-color 140ms ease;
}
div[data-testid="stButton"] > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button {
  background-color: var(--paper);
  color: var(--ink);
  border: 1px solid var(--line);
}
div[data-testid="stButton"] > button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {
  border-color: var(--ink);
  background-color: #faf8f5;
  transform: translateY(-1px);
}
div[data-testid="stButton"] > button[kind="primary"] {
  background-color: var(--obsidian);
  border: 1px solid var(--obsidian);
  color: #f5f3ef;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
  background-color: var(--obsidian-hover);
  border-color: var(--obsidian-hover);
  transform: translateY(-1px);
}

/* Textarea */
div[data-testid="stTextArea"] textarea {
  font-family: 'Manrope', sans-serif;
  font-size: 0.95rem;
  line-height: 1.55;
  background-color: var(--paper);
  color: var(--ink);
  border: 1px solid #cfc8bc;
  border-radius: var(--r);
}
div[data-testid="stTextArea"] textarea:focus {
  border-color: var(--ink);
  box-shadow: 0 0 0 1px var(--ink);
}

/* Masthead: deep obsidian banner with brass rule */
.ed-masthead {
  background: var(--obsidian);
  color: #f5f3ef;
  border-radius: var(--r);
  border-bottom: 3px solid var(--brass);
  padding: 1.2rem 1.5rem;
  margin-bottom: 1.15rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1.25rem;
  flex-wrap: wrap;
}
.ed-brand {
  display: flex;
  align-items: center;
  gap: 0.95rem;
}
.ed-mark {
  width: 38px;
  height: 38px;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px solid rgba(197, 155, 82, 0.45);
  border-radius: var(--r);
  background: rgba(255, 255, 255, 0.03);
  flex-shrink: 0;
}
.ed-title {
  font-size: 1.48rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.15;
  color: #f5f3ef;
  margin: 0;
}
.ed-sub {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  color: #b7b1a6;
  margin-top: 0.25rem;
}
.ed-thr-readout {
  text-align: right;
  border-left: 1px solid rgba(255, 255, 255, 0.14);
  padding-left: 1.25rem;
}
.ed-thr-lbl {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--brass);
}
.ed-thr-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.25rem;
  font-weight: 600;
  color: #f5f3ef;
  font-variant-numeric: tabular-nums;
}

/* Sidebar structural typography */
.sb-head {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 1rem;
  font-weight: 800;
  color: var(--ink);
  margin-bottom: 0.35rem;
}
.sb-rule {
  border: none;
  border-top: 1px solid #d2cbc0;
  margin: 0.85rem 0;
}
.sb-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--muted);
  margin-bottom: 0.45rem;
}
.sb-legend-item {
  display: flex;
  align-items: flex-start;
  gap: 0.5rem;
  font-size: 0.8rem;
  line-height: 1.42;
  color: var(--muted);
  margin-bottom: 0.5rem;
}
.sb-legend-item strong { color: var(--ink); }
.sq-dot {
  width: 8px;
  height: 8px;
  border-radius: 2px;
  margin-top: 0.34rem;
  flex-shrink: 0;
}
.sb-kv {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  font-size: 0.78rem;
  padding: 0.22rem 0;
  gap: 0.5rem;
}
.sb-kv span:first-child { color: var(--muted); white-space: nowrap; }
.sb-kv span:last-child {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  color: var(--ink);
  text-align: right;
  font-variant-numeric: tabular-nums;
}

/* Unified Sheet */
.sheet {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: var(--r);
  overflow: hidden;
  margin-top: 0.65rem;
  margin-bottom: 0.85rem;
}
.sheet-verdict {
  padding: 1.1rem 1.35rem;
  border-bottom: 1px solid var(--line);
  display: grid;
  grid-template-columns: 1.35fr 1fr;
  gap: 1.5rem;
  align-items: center;
}
.sheet-verdict.off  { background: var(--danger-tint); border-left: 4px solid var(--danger); }
.sheet-verdict.safe { background: var(--safe-tint);   border-left: 4px solid var(--safe); }
@media (max-width: 780px) {
  .sheet-verdict { grid-template-columns: 1fr; }
}
.v-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  margin-bottom: 0.28rem;
}
.v-eyebrow.off  { color: var(--danger); }
.v-eyebrow.safe { color: var(--safe); }
.v-title {
  font-size: 1.3rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0;
}
.v-delta {
  font-size: 0.82rem;
  color: var(--muted);
  margin-top: 0.2rem;
}

.prob-panel { display: flex; flex-direction: column; gap: 0.4rem; }
.prob-head {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
}
.prob-head span:first-child {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  text-transform: uppercase;
}
.prob-num {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.55rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1;
}
.prob-num.off  { color: var(--danger); }
.prob-num.safe { color: var(--safe); }
.bar-track {
  position: relative;
  height: 7px;
  background: rgba(22, 25, 29, 0.1);
  border-radius: 2px;
}
.bar-fill { height: 100%; border-radius: 2px; }
.bar-fill.off  { background: var(--danger); }
.bar-fill.safe { background: var(--safe); }
.bar-tick {
  position: absolute;
  top: -4px;
  bottom: -4px;
  width: 2px;
  background: var(--ink);
}

/* Band 2: Annotated Tweet */
.sheet-text-band {
  padding: 0.95rem 1.35rem;
  border-bottom: 1px solid var(--line-soft);
}
.band-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin-bottom: 0.4rem;
}
.tweet-prose {
  font-size: 1.02rem;
  line-height: 1.65;
  color: var(--ink);
  word-break: break-word;
}
mark.hl-t1 { background: rgba(180, 35, 24, 0.11); color: var(--danger); border-bottom: 2px solid var(--danger); padding: 0 2px; font-weight: 700; }
mark.hl-t2 { background: rgba(194, 65, 12, 0.10); color: var(--orange); border-bottom: 2px solid var(--orange); padding: 0 2px; font-weight: 700; }
mark.hl-t3 { background: rgba(161, 98, 7, 0.11);  color: var(--ochre);  border-bottom: 2px solid var(--ochre);  padding: 0 2px; font-weight: 700; }
mark.hl-ref { background: rgba(71, 85, 105, 0.10); color: var(--slate); border-bottom: 2px solid var(--slate); padding: 0 2px; font-weight: 600; }

.hl-key {
  display: flex;
  flex-wrap: wrap;
  gap: 0.95rem;
  margin-top: 0.55rem;
  font-size: 0.75rem;
  color: var(--muted);
}
.hl-key span { display: inline-flex; align-items: center; gap: 0.35rem; }
.hl-swatch { width: 10px; height: 3px; display: inline-block; }

/* Flush multi-cell strip */
.flush-strip-3, .flush-strip-4 {
  display: grid;
  background: var(--paper);
}
.flush-strip-3 {
  grid-template-columns: repeat(3, minmax(0, 1fr));
  border-bottom: 1px solid var(--line);
}
.flush-strip-4 {
  grid-template-columns: repeat(4, minmax(0, 1fr));
}
.flush-cell {
  padding: 0.85rem 1.25rem;
  border-right: 1px solid var(--line-soft);
}
.flush-cell:last-child { border-right: none; }
@media (max-width: 780px) {
  .flush-strip-3, .flush-strip-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .flush-cell { border-bottom: 1px solid var(--line-soft); }
}
.cell-k {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
  margin-bottom: 0.25rem;
}
.cell-v {
  font-size: 1.22rem;
  font-weight: 800;
  color: var(--ink);
  line-height: 1.2;
}
.cell-v.mono { font-size: 1.32rem; font-variant-numeric: tabular-nums; }
.cell-v.danger { color: var(--danger); }
.cell-v.safe   { color: var(--safe); }
.cell-v.ochre  { color: var(--ochre); }
.cell-sub {
  font-size: 0.76rem;
  color: var(--muted);
  margin-top: 0.2rem;
}

/* Band 3: Compact 5-row Signal Ledger */
.ledger-head {
  padding: 0.6rem 1.35rem;
  background: #faf9f6;
  border-bottom: 1px solid var(--line-soft);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  display: grid;
  grid-template-columns: 1.2fr 1.6fr auto;
  gap: 0.75rem;
}
.ledger-row {
  padding: 0.62rem 1.35rem;
  border-bottom: 1px solid var(--line-soft);
  display: grid;
  grid-template-columns: 1.2fr 1.6fr auto;
  gap: 0.75rem;
  align-items: center;
  font-size: 0.85rem;
}
.ledger-row:last-child { border-bottom: none; }
.ledger-row.is-on { background: #fffdfb; }
.sig-name {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-weight: 600;
  color: var(--ink);
}
.sig-dot { width: 7px; height: 7px; border-radius: 2px; flex-shrink: 0; }
.sig-dot.off    { background: #cbc4b8; }
.sig-dot.danger { background: var(--danger); }
.sig-dot.ochre  { background: var(--ochre); }
.sig-dot.ink    { background: var(--ink); }
.sig-evidence {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  color: var(--muted);
}
.sig-evidence.on { color: var(--ink); font-weight: 500; }
.sig-bin {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.78rem;
  font-weight: 700;
  min-width: 1.4rem;
  text-align: right;
  color: var(--muted);
}
.sig-bin.danger { color: var(--danger); }
.sig-bin.ochre  { color: var(--ochre); }
.sig-bin.ink    { color: var(--ink); }

.ref-footnote {
  font-size: 0.79rem;
  color: var(--muted);
  border-left: 2px solid var(--slate);
  padding: 0.25rem 0.75rem;
  margin-top: 0.35rem;
}

/* Batch integrated progress strip */
.prop-edge {
  display: flex;
  height: 5px;
  width: 100%;
  border-top: 1px solid var(--line-soft);
}
.prop-off  { background: var(--danger); }
.prop-safe { background: var(--safe); }

/* Tab 3 headers */
.rep-title {
  font-size: 0.92rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0.9rem 0 0.35rem 0;
}
.fig-label {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 0.35rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def _svg_brand_mark() -> str:
    return (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#c59b52" stroke-width="1.6" stroke-linecap="square">'
        '<polygon points="12 2 21 7 21 17 12 22 3 17 3 7"/>'
        '<line x1="7.5" y1="10" x2="16.5" y2="10"/>'
        '<line x1="9.5" y1="14" x2="14.5" y2="14"/>'
        "</svg>"
    )


def _svg_tuning_mark() -> str:
    return (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#16191d" stroke-width="1.8" stroke-linecap="square">'
        '<line x1="4" y1="7" x2="20" y2="7"/>'
        '<line x1="4" y1="17" x2="20" y2="17"/>'
        '<rect x="8" y="4" width="4" height="6" fill="#eae6de"/>'
        '<rect x="13" y="14" width="4" height="6" fill="#eae6de"/>'
        "</svg>"
    )


def _svg_verdict_mark(is_offensive: bool) -> str:
    if is_offensive:
        return (
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#b42318" stroke-width="2" stroke-linecap="square">'
            '<polygon points="12 2 22 12 12 22 2 12"/>'
            '<line x1="12" y1="8" x2="12" y2="13"/>'
            '<line x1="12" y1="16.5" x2="12.01" y2="16.5"/>'
            "</svg>"
        )
    return (
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#166534" stroke-width="2" stroke-linecap="square">'
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<polyline points="8 12.5 11 15.5 16.5 9"/>'
        "</svg>"
    )


def highlight_tweet_html(raw_text: str, t1_hits: list[str], t2_hits: list[str], t3_hits: list[str], ref_hits: list[str]) -> str:
    term_class: dict[str, str] = {}
    for term in ref_hits:
        term_class[term.lower()] = "hl-ref"
    for term in t3_hits:
        term_class[term.lower()] = "hl-t3"
    for term in t2_hits:
        term_class[term.lower()] = "hl-t2"
    for term in t1_hits:
        term_class[term.lower()] = "hl-t1"

    if not term_class:
        return html.escape(raw_text)

    sorted_terms = sorted(term_class.keys(), key=len, reverse=True)
    rx = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in sorted_terms) + r")(?!\w)", flags=re.IGNORECASE)

    parts: list[str] = []
    last_idx = 0
    for match in rx.finditer(raw_text):
        start, end = match.span()
        if start > last_idx:
            parts.append(html.escape(raw_text[last_idx:start]))
        cls = term_class.get(match.group(0).lower(), "hl-t3")
        parts.append(f'<mark class="{cls}">{html.escape(match.group(0))}</mark>')
        last_idx = end
    if last_idx < len(raw_text):
        parts.append(html.escape(raw_text[last_idx:]))
    return "".join(parts)


def _set_threshold(val: float) -> None:
    st.session_state["threshold"] = float(val)


def _set_tweet_input(val: str) -> None:
    st.session_state["tweet_input"] = val


def _clear_tweet_input() -> None:
    st.session_state["tweet_input"] = ""


def render_masthead(art: dict, threshold: float) -> None:
    model_name = html.escape(str(art["model_name"]))
    st.markdown(
        f"""
<div class="ed-masthead">
  <div class="ed-brand">
    <div class="ed-mark">{_svg_brand_mark()}</div>
    <div>
      <h1 class="ed-title">Phân loại Tweet Phản cảm</h1>
      <div class="ed-sub">Chính trị Ấn Độ 2019 · {model_name} · TF-IDF &amp; 4 Aux</div>
    </div>
  </div>
  <div class="ed-thr-readout">
    <div class="ed-thr-lbl">Ngưỡng hiện tại</div>
    <div class="ed-thr-val">{threshold:.2%}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(art: dict, default_thr: float) -> float:
    with st.sidebar:
        st.markdown(f'<div class="sb-head">{_svg_tuning_mark()}<span>Ngưỡng suy luận</span></div>', unsafe_allow_html=True)

        threshold = st.slider(
            "Ngưỡng phân loại P(Offensive)",
            min_value=0.02,
            max_value=0.95,
            step=0.01,
            key="threshold",
            label_visibility="collapsed",
        )

        p1, p2 = st.columns(2)
        p1.button("0.10", **_STRETCH, on_click=_set_threshold, args=(0.10,))
        p2.button("OOF", **_STRETCH, on_click=_set_threshold, args=(round(default_thr, 4),))
        p3, p4 = st.columns(2)
        p3.button("0.35", **_STRETCH, on_click=_set_threshold, args=(0.35,))
        p4.button("0.50", **_STRETCH, on_click=_set_threshold, args=(0.50,))

        st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sb-kicker">Nhãn mục tiêu</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="sb-legend-item">
  <span class="sq-dot" style="background:#b42318;"></span>
  <span><strong>1 — Phản cảm:</strong> Lăng mạ, chụp mũ hoặc miệt thị nhóm bảo vệ.</span>
</div>
<div class="sb-legend-item">
  <span class="sq-dot" style="background:#166534;"></span>
  <span><strong>0 — An toàn:</strong> Tin tức, trung tính hoặc chỉ trích hợp lệ.</span>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<hr class="sb-rule">', unsafe_allow_html=True)
        st.markdown('<div class="sb-kicker">Thông số mô hình</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="sb-kv"><span>Ngưỡng OOF</span><span>{default_thr:.4f}</span></div>
<div class="sb-kv"><span>Hệ số phụ</span><span>{art['aux_scale']}</span></div>
<div class="sb-kv"><span>Hiệu chỉnh</span><span>Platt Scaling</span></div>
            """,
            unsafe_allow_html=True,
        )
    return float(threshold)


def render_tab_single(art: dict, threshold: float) -> None:
    col_ex = st.columns(len(EXAMPLES))
    for col, (label, txt) in zip(col_ex, EXAMPLES.items()):
        col.button(label, **_STRETCH, on_click=_set_tweet_input, args=(txt,), key=f"ex_{label}")

    tweet_text = st.text_area(
        "Nội dung tweet",
        key="tweet_input",
        height=98,
        placeholder="Nhập tweet tiếng Anh hoặc Hinglish...",
        label_visibility="collapsed",
    )

    n_words_raw = len(tweet_text.split())
    act_l, act_m, act_r = st.columns([4.4, 1.35, 1.0])
    with act_l:
        st.caption(f"{n_words_raw} từ · {len(tweet_text)} ký tự")
    with act_m:
        analyze_clicked = st.button("Phân tích", type="primary", **_STRETCH)
    with act_r:
        st.button("Xóa", **_STRETCH, on_click=_clear_tweet_input)

    if not tweet_text.strip():
        if analyze_clicked:
            st.warning("Vui lòng nhập nội dung tweet.")
        else:
            st.info("Nhập văn bản hoặc chọn một mẫu phía trên.")
        return

    res_df = predict_texts([tweet_text], art, threshold)
    row = res_df.iloc[0]
    prob = float(row["xac_suat_phan_cam"])
    pred = int(row["du_doan_is_offensive"])
    delta_thr = prob - threshold

    v_cls = "off" if pred == 1 else "safe"
    v_label = "PHẢN CẢM · NHÃN 1" if pred == 1 else "AN TOÀN · NHÃN 0"
    v_title = "Phát hiện nội dung công kích / phản cảm" if pred == 1 else "Không phát hiện nội dung phản cảm"
    v_delta = (
        f"Vượt ngưỡng +{abs(delta_thr):.1%} (ngưỡng {threshold:.1%})"
        if delta_thr >= 0
        else f"Dưới ngưỡng -{abs(delta_thr):.1%} (ngưỡng {threshold:.1%})"
    )

    prob_pct = min(max(prob * 100.0, 0.0), 100.0)
    thr_pct = min(max(threshold * 100.0, 1.5), 98.5)

    highlighted = highlight_tweet_html(
        tweet_text,
        row["t1_hits"],
        row["t2_hits"],
        row["t3_hits"],
        row["ref_hits"],
    )

    lang_lbl = "Hinglish" if int(row["is_hinglish"]) else "Tiếng Anh"
    pol = float(row["tb_polarity"])
    if pol < -0.05:
        pol_lbl, pol_cls = "Tiêu cực", "danger"
    elif pol > 0.05:
        pol_lbl, pol_cls = "Tích cực", "safe"
    else:
        pol_lbl, pol_cls = "Trung tính", ""

    n_active = (
        int(row["has_protected_hate"])
        + int(row["has_personal_insult"])
        + int(row["has_political_slang"])
        + int(row["is_hinglish"])
        + int(row["is_negative_sentiment"])
    )

    ledger_items = [
        ("Miệt thị nhóm bảo vệ", int(row["has_protected_hate"]), ", ".join(row["t1_hits"]) or "—", "danger"),
        ("Lăng mạ cá nhân", int(row["has_personal_insult"]), ", ".join(row["t2_hits"]) or "—", "danger"),
        ("Chụp mũ chính trị", int(row["has_political_slang"]), ", ".join(row["t3_hits"]) or "—", "ochre"),
        ("Pha trộn Hinglish", int(row["is_hinglish"]), f"en = {row['english_ratio']:.2f}", "ink"),
        ("Cảm xúc tiêu cực", int(row["is_negative_sentiment"]), f"pol = {row['tb_polarity']:+.2f}", "ochre"),
    ]

    ledger_rows_html = []
    for name, val, ev_txt, tone in ledger_items:
        on = val == 1
        row_cls = "is-on" if on else ""
        dot_cls = tone if on else "off"
        ev_cls = "on" if on else ""
        bin_cls = tone if on else ""
        ledger_rows_html.append(
            f'<div class="ledger-row {row_cls}">'
            f'<div class="sig-name"><span class="sig-dot {dot_cls}"></span><span>{html.escape(name)}</span></div>'
            f'<div class="sig-evidence {ev_cls}">{html.escape(ev_txt)}</div>'
            f'<div class="sig-bin {bin_cls}">{val}</div>'
            f"</div>"
        )

    st.markdown(
        f"""
<div class="sheet">
  <div class="sheet-verdict {v_cls}">
    <div>
      <div class="v-eyebrow {v_cls}">{_svg_verdict_mark(pred == 1)}<span>{v_label}</span></div>
      <h2 class="v-title">{v_title}</h2>
      <div class="v-delta">{v_delta}</div>
    </div>
    <div class="prob-panel">
      <div class="prob-head">
        <span>Xác suất P(Offensive)</span>
        <span class="prob-num {v_cls}">{prob:.2%}</span>
      </div>
      <div class="bar-track">
        <div class="bar-fill {v_cls}" style="width:{prob_pct:.2f}%;"></div>
        <div class="bar-tick" style="left:{thr_pct:.2f}%;"></div>
      </div>
    </div>
  </div>

  <div class="sheet-text-band">
    <div class="band-label">Văn bản phân tích</div>
    <div class="tweet-prose">{highlighted}</div>
    <div class="hl-key">
      <span><i class="hl-swatch" style="background:var(--danger);"></i>T1 Bảo vệ</span>
      <span><i class="hl-swatch" style="background:var(--orange);"></i>T2 Lăng mạ</span>
      <span><i class="hl-swatch" style="background:var(--ochre);"></i>T3 Chính trị</span>
      <span><i class="hl-swatch" style="background:var(--slate);"></i>Ref Thời sự</span>
    </div>
  </div>

  <div class="flush-strip-3">
    <div class="flush-cell">
      <div class="cell-k">Ngôn ngữ</div>
      <div class="cell-v">{lang_lbl}</div>
      <div class="cell-sub">Tỷ lệ Anh {row['english_ratio']:.2f} · {int(row['n_words'])} từ</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Cảm xúc TextBlob</div>
      <div class="cell-v mono {pol_cls}">{pol:+.2f}</div>
      <div class="cell-sub">{pol_lbl}</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Tín hiệu kích hoạt</div>
      <div class="cell-v mono">{n_active} / 5</div>
      <div class="cell-sub">Đặc trưng nhị phân</div>
    </div>
  </div>

  <div class="ledger-head">
    <span>Đặc trưng</span>
    <span>Bằng chứng / Chỉ số</span>
    <span style="text-align:right;">0 / 1</span>
  </div>
  {"".join(ledger_rows_html)}
</div>
        """,
        unsafe_allow_html=True,
    )

    if row["ref_hits"]:
        refs = html.escape(", ".join(row["ref_hits"]))
        st.markdown(
            f'<div class="ref-footnote">Từ khóa thời sự tách nhiễu (không tự gán nhãn thù ghét): <code>{refs}</code></div>',
            unsafe_allow_html=True,
        )


def render_tab_batch(art: dict, threshold: float) -> None:
    mode = st.radio(
        "Nguồn dữ liệu:",
        ["Nhập nhiều dòng", "Tải lên CSV"],
        horizontal=True,
        label_visibility="collapsed",
    )

    texts_to_run: list[str] = []
    if mode == "Nhập nhiều dòng":
        multi_txt = st.text_area(
            "Mỗi dòng một tweet:",
            value="\n".join(EXAMPLES.values()),
            height=135,
            label_visibility="collapsed",
        )
        texts_to_run = [line.strip() for line in multi_txt.splitlines() if line.strip()]
    else:
        up = st.file_uploader("Chọn tệp CSV (UTF-8)", type=["csv"])
        if up is not None:
            up_df = pd.read_csv(up)
            c_col, c_max = st.columns([2, 1])
            col_name = c_col.selectbox("Cột văn bản:", up_df.columns.tolist())
            max_rows = c_max.number_input("Số dòng tối đa:", min_value=1, max_value=5000, value=min(500, max(1, len(up_df))))
            texts_to_run = up_df[col_name].dropna().astype(str).head(int(max_rows)).tolist()

    b_left, b_right = st.columns([3.8, 1.4])
    with b_left:
        st.caption(f"{len(texts_to_run)} dòng · ngưỡng {threshold:.2%}")
    with b_right:
        run_batch = st.button("Phân tích hàng loạt", type="primary", **_STRETCH)

    if run_batch:
        if not texts_to_run:
            st.warning("Chưa có dữ liệu hợp lệ.")
        else:
            st.session_state["batch_df"] = predict_texts(texts_to_run, art, threshold)

    if "batch_df" not in st.session_state or st.session_state["batch_df"] is None:
        st.info("Bấm **Phân tích hàng loạt** để thống kê và xuất tệp CSV.")
        return

    batch_df = st.session_state["batch_df"].copy()
    batch_df["du_doan_is_offensive"] = (batch_df["xac_suat_phan_cam"] >= threshold).astype(int)

    total = len(batch_df)
    n_off = int(batch_df["du_doan_is_offensive"].sum())
    n_safe = total - n_off
    n_hing = int(batch_df["is_hinglish"].sum())
    pct_off = (100.0 * n_off / total) if total else 0.0
    pct_safe = 100.0 - pct_off
    pct_hing = (100.0 * n_hing / total) if total else 0.0

    st.markdown(
        f"""
<div class="sheet">
  <div class="flush-strip-4">
    <div class="flush-cell">
      <div class="cell-k">Tổng số tweet</div>
      <div class="cell-v mono">{total}</div>
      <div class="cell-sub">Ngưỡng {threshold:.2%}</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Phản cảm (1)</div>
      <div class="cell-v mono danger">{n_off}</div>
      <div class="cell-sub">{pct_off:.1f}%</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">An toàn (0)</div>
      <div class="cell-v mono safe">{n_safe}</div>
      <div class="cell-sub">{pct_safe:.1f}%</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Hinglish</div>
      <div class="cell-v mono">{n_hing}</div>
      <div class="cell-sub">{pct_hing:.1f}%</div>
    </div>
  </div>
  <div class="prop-edge">
    <div class="prop-off" style="width:{pct_off:.2f}%;"></div>
    <div class="prop-safe" style="width:{pct_safe:.2f}%;"></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    if alt is not None and total > 0:
        chart_df = batch_df[["xac_suat_phan_cam", "du_doan_is_offensive"]].copy()
        chart_df["Nhãn"] = np.where(chart_df["du_doan_is_offensive"] == 1, "Phản cảm (1)", "An toàn (0)")
        hist = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2, opacity=0.9)
            .encode(
                x=alt.X("xac_suat_phan_cam:Q", bin=alt.Bin(step=0.05, extent=[0, 1]), title="Xác suất P(Offensive)"),
                y=alt.Y("count():Q", title="Số tweet"),
                color=alt.Color(
                    "Nhãn:N",
                    scale=alt.Scale(domain=["An toàn (0)", "Phản cảm (1)"], range=["#166534", "#b42318"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[alt.Tooltip("Nhãn:N"), alt.Tooltip("count():Q", title="Số tweet")],
            )
            .properties(height=195)
        )
        thr_rule = (
            alt.Chart(pd.DataFrame({"thr": [threshold]}))
            .mark_rule(color="#16191d", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="thr:Q")
        )
        st.altair_chart((hist + thr_rule).configure_view(strokeWidth=0), **_STRETCH)

    f_col, d_col = st.columns([3.8, 1.4])
    with f_col:
        flt = st.radio(
            "Lọc:",
            ["Tất cả", "Phản cảm (1)", "An toàn (0)", "Hinglish"],
            horizontal=True,
            label_visibility="collapsed",
        )
    filtered_df = batch_df
    if flt == "Phản cảm (1)":
        filtered_df = batch_df[batch_df["du_doan_is_offensive"] == 1]
    elif flt == "An toàn (0)":
        filtered_df = batch_df[batch_df["du_doan_is_offensive"] == 0]
    elif flt == "Hinglish":
        filtered_df = batch_df[batch_df["is_hinglish"] == 1]

    show_cols = [
        "van_ban_goc", "du_doan_is_offensive", "xac_suat_phan_cam",
        "has_protected_hate", "has_personal_insult", "has_political_slang",
        "is_hinglish", "is_negative_sentiment", "explanation_vi",
    ]
    csv_bytes = filtered_df[show_cols].to_csv(index=False).encode("utf-8-sig")
    with d_col:
        st.download_button(
            "Tải kết quả CSV",
            data=csv_bytes,
            file_name="ket_qua_du_doan_streamlit.csv",
            mime="text/csv",
            **_STRETCH,
        )

    st.dataframe(
        filtered_df[show_cols],
        **_STRETCH,
        hide_index=True,
        column_config={
            "van_ban_goc": st.column_config.TextColumn("Nội dung tweet", width="large"),
            "du_doan_is_offensive": st.column_config.NumberColumn("Nhãn", format="%d"),
            "xac_suat_phan_cam": st.column_config.ProgressColumn(
                "Xác suất",
                min_value=0.0,
                max_value=1.0,
                format="%.4f",
            ),
            "has_protected_hate": st.column_config.NumberColumn("T1", format="%d"),
            "has_personal_insult": st.column_config.NumberColumn("T2", format="%d"),
            "has_political_slang": st.column_config.NumberColumn("T3", format="%d"),
            "is_hinglish": st.column_config.NumberColumn("Hinglish", format="%d"),
            "is_negative_sentiment": st.column_config.NumberColumn("Tiêu cực", format="%d"),
            "explanation_vi": st.column_config.TextColumn("Diễn giải", width="large"),
        },
    )


def _read_csv_safe(path: Path) -> pd.DataFrame | None:
    if path.exists():
        return pd.read_csv(path)
    return None


def render_tab_report() -> None:
    df_test = _read_csv_safe(TABLES_DIR / "tbl_b6_ket_qua_test.csv")
    df_cv = _read_csv_safe(TABLES_DIR / "tbl_b6_so_sanh_cv.csv")
    df_ai = _read_csv_safe(TABLES_DIR / "tbl_b6_danh_gia_tren_300_mau_ai.csv")
    df_b4 = _read_csv_safe(TABLES_DIR / "tbl_b4_kappa_va_nhat_quan.csv")
    df_ft = _read_csv_safe(TABLES_DIR / "tbl_b6_so_sanh_truoc_sau_finetune.csv")

    test_pr, test_f1, test_detail, pr_delta = "0.5198", "0.4805", "P 44.2% · R 52.6%", "vs TextBlob 0.0543"
    if df_test is not None and not df_test.empty:
        r0 = df_test.iloc[0]
        test_pr = f"{float(r0['PR_AUC']):.4f}"
        test_f1 = f"{float(r0['F1']):.4f}"
        test_detail = f"P {float(r0['Precision']):.1%} · R {float(r0['Recall']):.1%}"
        if len(df_test) > 1:
            tb_pr = float(df_test.iloc[1]["PR_AUC"])
            if tb_pr > 0:
                pr_delta = f"Gấp {float(r0['PR_AUC']) / tb_pr:.1f}× TextBlob"

    ai_pr, ai_f1, ai_kappa = "0.6173", "F1 47.20%", "+0.2952"
    if df_ai is not None and not df_ai.empty:
        ra = df_ai.iloc[0]
        ai_pr = f"{float(ra['PR_AUC_vs_AI']):.4f}"
        ai_f1 = f"F1 {float(ra['F1_%']):.2f}% ({int(ra['So_mau_AI'])} mẫu)"
        ai_kappa = f"{float(ra['Cohens_Kappa_vs_AI']):+.4f}"

    kappa_foot = "vs chuẩn AI"
    if df_b4 is not None and not df_b4.empty:
        kappa_foot = f"Từ {float(df_b4.iloc[0]['Cohens_Kappa']):+.4f} (Cardiff)"

    st.markdown(
        f"""
<div class="sheet">
  <div class="flush-strip-4">
    <div class="flush-cell">
      <div class="cell-k">Test PR-AUC</div>
      <div class="cell-v mono">{test_pr}</div>
      <div class="cell-sub">{html.escape(pr_delta)}</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Test F1-score</div>
      <div class="cell-v mono">{test_f1}</div>
      <div class="cell-sub">{html.escape(test_detail)}</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">AI-300 PR-AUC</div>
      <div class="cell-v mono safe">{ai_pr}</div>
      <div class="cell-sub">{html.escape(ai_f1)}</div>
    </div>
    <div class="flush-cell">
      <div class="cell-k">Cohen's Kappa</div>
      <div class="cell-v mono">{ai_kappa}</div>
      <div class="cell-sub">{html.escape(kappa_foot)}</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    view = st.radio(
        "Nhóm báo cáo:",
        ["Hiệu năng B6", "Kiểm chứng B4 & Fine-tune"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Hiệu năng B6":
        st.markdown('<div class="rep-title">1. Kết quả trên tập Test (B6)</div>', unsafe_allow_html=True)
        if df_test is not None:
            st.dataframe(df_test, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_ket_qua_test.csv")

        st.markdown('<div class="rep-title">2. So sánh 4 mô hình trên 5-fold CV (B6)</div>', unsafe_allow_html=True)
        if df_cv is not None:
            st.dataframe(df_cv, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_so_sanh_cv.csv")

        st.markdown('<div class="rep-title">Biểu đồ hiệu năng</div>', unsafe_allow_html=True)
        figs_b6 = [
            ("So sánh 4 mô hình (5-fold CV)", FIGURES_DIR / "fig_b6_so_sanh_4_mo_hinh.png"),
            ("Precision–Recall trên tập Test", FIGURES_DIR / "fig_b6_pr_curve_test.png"),
            ("Ma trận nhầm lẫn tập Test", FIGURES_DIR / "fig_b6_ma_tran_nham_lan.png"),
        ]
        cols = st.columns(2)
        for idx, (cap, fpath) in enumerate(figs_b6):
            if fpath.exists():
                with cols[idx % 2]:
                    st.markdown(f'<div class="fig-label">{html.escape(cap)}</div>', unsafe_allow_html=True)
                    st.image(str(fpath), **_STRETCH)
    else:
        st.markdown('<div class="rep-title">1. Cardiff gốc vs Nhãn tinh chỉnh trên 300 mẫu AI (B4)</div>', unsafe_allow_html=True)
        if df_b4 is not None:
            st.dataframe(df_b4, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b4_kappa_va_nhat_quan.csv")

        st.markdown('<div class="rep-title">2. Đánh giá trên 300 mẫu chuẩn AI (B6)</div>', unsafe_allow_html=True)
        if df_ai is not None:
            st.dataframe(df_ai, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_danh_gia_tren_300_mau_ai.csv")

        st.markdown('<div class="rep-title">3. Trước / Sau Fine-tune (B6 v1 vs v2)</div>', unsafe_allow_html=True)
        if df_ft is not None:
            st.dataframe(df_ft, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_so_sanh_truoc_sau_finetune.csv")

        st.markdown('<div class="rep-title">Biểu đồ đối chiếu</div>', unsafe_allow_html=True)
        figs_b4 = [
            ("Cardiff gốc vs Nhãn tinh chỉnh (B4)", FIGURES_DIR / "fig_b4_so_sanh_cardiff_vs_ai.png"),
            ("Trước / Sau Fine-tune (B6 v1 vs v2)", FIGURES_DIR / "fig_b6_so_sanh_truoc_sau_finetune.png"),
        ]
        cols = st.columns(2)
        for idx, (cap, fpath) in enumerate(figs_b4):
            if fpath.exists():
                with cols[idx % 2]:
                    st.markdown(f'<div class="fig-label">{html.escape(cap)}</div>', unsafe_allow_html=True)
                    st.image(str(fpath), **_STRETCH)


def render_app() -> None:
    st.set_page_config(
        page_title="Phân loại Tweet Phản cảm — Chính trị Ấn Độ 2019",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    art = load_artifacts()
    default_thr = float(art["threshold"])

    if "threshold" not in st.session_state:
        st.session_state["threshold"] = round(default_thr, 4)
    if "tweet_input" not in st.session_state:
        st.session_state["tweet_input"] = EXAMPLES["Hinglish"]

    threshold = render_sidebar(art, default_thr)
    render_masthead(art, threshold)

    tab1, tab2, tab3 = st.tabs([
        "Kiểm tra Tweet",
        "Phân tích hàng loạt",
        "Báo cáo Mô hình",
    ])

    with tab1:
        render_tab_single(art, threshold)
    with tab2:
        render_tab_batch(art, threshold)
    with tab3:
        render_tab_report()


if __name__ == "__main__":
    render_app()
