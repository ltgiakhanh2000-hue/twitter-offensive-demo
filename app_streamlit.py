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
    "Tin tức trung tính": "india shoots down live satellite orbit joins elite group nations have such capability modi",
    "Chỉ trích chính sách": "demonetization damaged small businesses and youth still want jobs modi govt must answer",
    "Lăng mạ tiếng Anh": "you idiots and morons keep barking lies shameless modi govt",
    "Lăng mạ Hinglish": "pappu chutiya aur chowkidar chor hai sab milkar desh loot rahe hain",
    "Thù ghét nhóm bảo vệ": "pro pakistani jihadi mullahs and anti national traitors want break india",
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
# UI Design System (taste-skill: cool-white-slate + Manrope & JetBrains Mono)
# ---------------------------------------------------------------------------

def inject_custom_css() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #f7f9fa;
  --surface: #ecf0f2;
  --card: #ffffff;
  --ink: #1f3038;
  --muted: #5d6b72;
  --border: #d8e1e5;
  --border-strong: #bcc9cf;

  --accent: #0d7480;
  --accent-hover: #0a5c66;
  --accent-soft: #e6f4f5;

  --danger: #b91c1c;
  --danger-bg: #fef2f2;
  --danger-border: #fecaca;

  --safe: #0f766e;
  --safe-bg: #f0fdfa;
  --safe-border: #99f6e4;

  --warn: #b45309;
  --warn-bg: #fffbeb;
  --warn-border: #fde68a;

  --orange: #c2410c;
  --orange-bg: #fff7ed;
  --orange-border: #fed7aa;

  --ref: #334155;
  --ref-bg: #f1f5f9;
  --ref-border: #cbd5e1;

  --r-card: 12px;
  --r-ctrl: 8px;
  --r-pill: 999px;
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
  background: rgba(247, 249, 250, 0.88);
  backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(216, 225, 229, 0.55);
}

.block-container {
  max-width: 1240px;
  padding-top: 2.6rem;
  padding-bottom: 3rem;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
  background-color: var(--surface);
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.5rem;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  padding-left: 0.45rem;
  padding-right: 0.45rem;
  font-size: 0.8rem;
}

/* Tabs */
div[data-testid="stTabs"] [role="tab"] {
  font-family: 'Manrope', sans-serif;
  font-weight: 600;
  font-size: 0.94rem;
  color: var(--muted);
  padding: 0.65rem 1.05rem;
  border-radius: var(--r-ctrl) var(--r-ctrl) 0 0;
  transition: color 160ms ease, background-color 160ms ease;
}
div[data-testid="stTabs"] [role="tab"]:hover {
  color: var(--ink);
  background-color: rgba(13, 116, 128, 0.05);
}
div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--accent);
  font-weight: 700;
}
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
  background-color: var(--accent);
  height: 3px;
  border-radius: 3px 3px 0 0;
}
div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
  border-bottom: 1px solid var(--border);
  gap: 0.25rem;
  margin-bottom: 1rem;
}

/* Buttons */
div[data-testid="stButton"] > button,
div[data-testid="stDownloadButton"] > button {
  font-family: 'Manrope', sans-serif;
  font-weight: 600;
  font-size: 0.875rem;
  border-radius: var(--r-ctrl);
  min-height: 2.5rem;
  transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease, background-color 160ms ease;
}
div[data-testid="stButton"] > button[kind="secondary"],
div[data-testid="stDownloadButton"] > button {
  background-color: var(--card);
  color: var(--ink);
  border: 1px solid var(--border);
  box-shadow: 0 1px 2px rgba(31, 48, 56, 0.04);
}
div[data-testid="stButton"] > button[kind="secondary"]:hover,
div[data-testid="stDownloadButton"] > button:hover {
  border-color: var(--accent);
  color: var(--accent);
  background-color: var(--accent-soft);
  transform: translateY(-1px);
}
div[data-testid="stButton"] > button[kind="primary"] {
  background-color: var(--accent);
  border: 1px solid var(--accent);
  color: #ffffff;
  box-shadow: 0 2px 6px rgba(13, 116, 128, 0.22);
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
  background-color: var(--accent-hover);
  border-color: var(--accent-hover);
  transform: translateY(-1px);
  box-shadow: 0 4px 10px rgba(13, 116, 128, 0.28);
}

/* Text areas & inputs */
div[data-testid="stTextArea"] textarea {
  font-family: 'Manrope', sans-serif;
  font-size: 0.96rem;
  line-height: 1.55;
  background-color: var(--card);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: var(--r-ctrl);
}
div[data-testid="stTextArea"] textarea:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px rgba(13, 116, 128, 0.16);
}

/* Masthead */
.masthead {
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: var(--r-card);
  padding: 1.35rem 1.6rem;
  margin-bottom: 1.25rem;
  box-shadow: 0 1px 3px rgba(31, 48, 56, 0.04);
}
.masthead-top {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}
.masthead-brand {
  display: flex;
  align-items: center;
  gap: 0.95rem;
}
.masthead-icon {
  width: 44px;
  height: 44px;
  border-radius: 10px;
  background: var(--accent-soft);
  border: 1px solid #bfe3e7;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  color: var(--accent);
}
.masthead-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 0.2rem;
}
.masthead-title {
  font-size: 1.65rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.2;
  color: var(--ink);
  margin: 0;
}
.masthead-sub {
  font-size: 0.9rem;
  color: var(--muted);
  margin-top: 0.25rem;
}
.spec-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 1rem;
  padding-top: 0.9rem;
  border-top: 1px solid var(--border);
}
.spec-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--r-pill);
  padding: 0.3rem 0.75rem;
  font-size: 0.78rem;
  color: var(--muted);
}
.spec-pill strong {
  font-family: 'JetBrains Mono', monospace;
  font-weight: 600;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
}

/* Sidebar cards */
.sb-section-title {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--muted);
  margin: 0.9rem 0 0.45rem 0;
}
.sb-label-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-ctrl);
  padding: 0.72rem 0.85rem;
  margin-bottom: 0.55rem;
}
.sb-label-card.danger { border-left: 3px solid var(--danger); }
.sb-label-card.safe   { border-left: 3px solid var(--safe); }
.sb-label-head {
  font-size: 0.83rem;
  font-weight: 700;
  color: var(--ink);
  margin-bottom: 0.2rem;
}
.sb-label-desc {
  font-size: 0.78rem;
  line-height: 1.45;
  color: var(--muted);
}
.sb-meta-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-ctrl);
  padding: 0.75rem 0.85rem;
  margin-top: 0.75rem;
  font-size: 0.79rem;
}
.sb-meta-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.22rem 0;
  border-bottom: 1px dashed var(--border);
  gap: 0.5rem;
}
.sb-meta-row:last-child { border-bottom: none; }
.sb-meta-k {
  color: var(--muted);
  white-space: nowrap;
}
.sb-meta-v {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  text-align: right;
}

/* Section labels */
.section-kicker {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--muted);
  margin-bottom: 0.45rem;
}

/* Verdict hero card */
.verdict-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-card);
  padding: 1.35rem 1.5rem;
  margin: 0.75rem 0 1rem 0;
  box-shadow: 0 2px 6px rgba(31, 48, 56, 0.04);
}
.verdict-card.is-off {
  border-color: var(--danger-border);
  border-left: 5px solid var(--danger);
  background: linear-gradient(135deg, #ffffff 65%, var(--danger-bg) 100%);
}
.verdict-card.is-safe {
  border-color: var(--safe-border);
  border-left: 5px solid var(--safe);
  background: linear-gradient(135deg, #ffffff 65%, var(--safe-bg) 100%);
}
.verdict-grid {
  display: grid;
  grid-template-columns: 1.25fr 1fr;
  gap: 1.5rem;
  align-items: center;
}
@media (max-width: 820px) {
  .verdict-grid { grid-template-columns: 1fr; }
}
.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  padding: 0.28rem 0.7rem;
  border-radius: var(--r-pill);
  margin-bottom: 0.55rem;
}
.status-pill.off {
  background: var(--danger-bg);
  color: var(--danger);
  border: 1px solid var(--danger-border);
}
.status-pill.safe {
  background: var(--safe-bg);
  color: var(--safe);
  border: 1px solid var(--safe-border);
}
.verdict-title {
  font-size: 1.38rem;
  font-weight: 800;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0 0 0.3rem 0;
}
.verdict-sub {
  font-size: 0.88rem;
  color: var(--muted);
}
.gauge-box {
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--r-ctrl);
  padding: 0.9rem 1rem;
}
.gauge-top {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.55rem;
}
.gauge-label {
  font-size: 0.8rem;
  font-weight: 600;
  color: var(--muted);
}
.gauge-val {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.65rem;
  font-weight: 700;
  font-variant-numeric: tabular-nums;
  line-height: 1;
}
.gauge-val.off { color: var(--danger); }
.gauge-val.safe { color: var(--safe); }
.gauge-track {
  position: relative;
  height: 12px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--r-pill);
  overflow: visible;
}
.gauge-fill {
  height: 100%;
  border-radius: var(--r-pill);
  transition: width 260ms ease;
}
.gauge-fill.off { background: linear-gradient(90deg, #ef4444, #b91c1c); }
.gauge-fill.safe { background: linear-gradient(90deg, #14b8a6, #0d7480); }
.gauge-thr {
  position: absolute;
  top: -5px;
  bottom: -5px;
  width: 2px;
  background: var(--ink);
  z-index: 2;
}
.gauge-thr::after {
  content: attr(data-thr);
  position: absolute;
  top: 17px;
  left: 50%;
  transform: translateX(-50%);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  color: var(--ink);
  white-space: nowrap;
}
.gauge-scale {
  display: flex;
  justify-content: space-between;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  color: var(--muted);
  margin-top: 1.15rem;
}

/* Highlighted token preview */
.preview-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-card);
  padding: 1rem 1.25rem;
  margin-bottom: 1rem;
}
.preview-text {
  font-size: 1rem;
  line-height: 1.7;
  color: var(--ink);
  word-break: break-word;
  padding: 0.65rem 0.85rem;
  background: var(--bg);
  border: 1px solid var(--border);
  border-radius: var(--r-ctrl);
}
mark.tok-t1 {
  background: var(--danger-bg);
  color: var(--danger);
  border: 1px solid var(--danger-border);
  border-radius: 5px;
  padding: 0.08rem 0.35rem;
  font-weight: 700;
}
mark.tok-t2 {
  background: var(--orange-bg);
  color: var(--orange);
  border: 1px solid var(--orange-border);
  border-radius: 5px;
  padding: 0.08rem 0.35rem;
  font-weight: 700;
}
mark.tok-t3 {
  background: var(--warn-bg);
  color: var(--warn);
  border: 1px solid var(--warn-border);
  border-radius: 5px;
  padding: 0.08rem 0.35rem;
  font-weight: 700;
}
mark.tok-ref {
  background: var(--ref-bg);
  color: var(--ref);
  border: 1px solid var(--ref-border);
  border-radius: 5px;
  padding: 0.08rem 0.35rem;
  font-weight: 600;
}
.legend-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
  margin-top: 0.65rem;
  font-size: 0.76rem;
  color: var(--muted);
}
.legend-item {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.dot {
  width: 9px;
  height: 9px;
  border-radius: 3px;
  display: inline-block;
}

/* Telemetry & KPI cards */
.kpi-grid-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.85rem;
  margin-bottom: 1rem;
}
.kpi-grid-4 {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.85rem;
  margin: 0.75rem 0 1rem 0;
}
@media (max-width: 900px) {
  .kpi-grid-3, .kpi-grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .kpi-grid-3, .kpi-grid-4 { grid-template-columns: 1fr; }
}
.kpi-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-card);
  padding: 0.95rem 1.1rem;
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.kpi-label {
  font-size: 0.78rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 0.35rem;
}
.kpi-value {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.48rem;
  font-weight: 700;
  color: var(--ink);
  font-variant-numeric: tabular-nums;
  line-height: 1.15;
}
.kpi-value.accent { color: var(--accent); }
.kpi-value.danger { color: var(--danger); }
.kpi-value.safe   { color: var(--safe); }
.kpi-value.text-mode {
  font-family: 'Manrope', sans-serif;
  font-size: 1.3rem;
  font-weight: 800;
  letter-spacing: -0.015em;
}
.kpi-foot {
  font-size: 0.76rem;
  color: var(--muted);
  margin-top: 0.35rem;
}

/* 5-Signal diagnostic grid */
.signal-grid {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  gap: 0.75rem;
  margin-bottom: 1rem;
}
@media (max-width: 1080px) {
  .signal-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  .signal-grid { grid-template-columns: 1fr; }
}
.sig-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-card);
  padding: 0.85rem 0.9rem;
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}
.sig-card.active-danger {
  border-color: var(--danger-border);
  background: #fffafa;
}
.sig-card.active-warn {
  border-color: var(--warn-border);
  background: #fffdf5;
}
.sig-card.active-teal {
  border-color: #b7e1e5;
  background: #f6fbfc;
}
.sig-badge {
  display: inline-block;
  align-self: flex-start;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem;
  font-weight: 600;
  padding: 0.16rem 0.5rem;
  border-radius: var(--r-pill);
}
.sig-badge.off { background: var(--surface); color: var(--muted); }
.sig-badge.on-danger { background: var(--danger-bg); color: var(--danger); border: 1px solid var(--danger-border); }
.sig-badge.on-warn   { background: var(--warn-bg); color: var(--warn); border: 1px solid var(--warn-border); }
.sig-badge.on-teal   { background: var(--accent-soft); color: var(--accent); border: 1px solid #b7e1e5; }
.sig-title {
  font-size: 0.86rem;
  font-weight: 700;
  color: var(--ink);
  line-height: 1.3;
}
.sig-key {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.7rem;
  color: var(--muted);
}
.sig-desc {
  font-size: 0.76rem;
  color: var(--muted);
  line-height: 1.4;
}
.sig-chips {
  display: flex;
  flex-wrap: wrap;
  gap: 0.3rem;
  margin-top: auto;
  padding-top: 0.25rem;
}
.chip {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.71rem;
  background: var(--bg);
  border: 1px solid var(--border);
  color: var(--ink);
  border-radius: 5px;
  padding: 0.1rem 0.42rem;
}

/* Summary synthesis box */
.synthesis-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: var(--r-ctrl);
  padding: 0.85rem 1.05rem;
  margin-bottom: 0.85rem;
  font-size: 0.88rem;
  line-height: 1.55;
  color: var(--ink);
}
.ref-note {
  background: var(--ref-bg);
  border: 1px solid var(--ref-border);
  border-radius: var(--r-ctrl);
  padding: 0.6rem 0.9rem;
  margin-bottom: 0.85rem;
  font-size: 0.81rem;
  color: var(--ref);
}

/* Batch stacked bar */
.batch-bar-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--r-card);
  padding: 1rem 1.2rem;
  margin-bottom: 1rem;
}
.stacked-bar {
  display: flex;
  height: 14px;
  border-radius: var(--r-pill);
  overflow: hidden;
  background: var(--surface);
  margin: 0.5rem 0;
}
.stacked-off  { background: var(--danger); }
.stacked-safe { background: var(--safe); }

/* Tab 3 report framing */
.table-card-title {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--ink);
  margin: 0.95rem 0 0.35rem 0;
}
.fig-caption {
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 0.4rem;
}
</style>
        """,
        unsafe_allow_html=True,
    )


def highlight_tweet_html(raw_text: str, t1_hits: list[str], t2_hits: list[str], t3_hits: list[str], ref_hits: list[str]) -> str:
    term_class: dict[str, str] = {}
    for term in ref_hits:
        term_class[term.lower()] = "tok-ref"
    for term in t3_hits:
        term_class[term.lower()] = "tok-t3"
    for term in t2_hits:
        term_class[term.lower()] = "tok-t2"
    for term in t1_hits:
        term_class[term.lower()] = "tok-t1"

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
        cls = term_class.get(match.group(0).lower(), "tok-t3")
        parts.append(f'<mark class="{cls}">{html.escape(match.group(0))}</mark>')
        last_idx = end
    if last_idx < len(raw_text):
        parts.append(html.escape(raw_text[last_idx:]))
    return "".join(parts)


def build_vietnamese_summary(row: pd.Series) -> str:
    reasons: list[str] = []
    if int(row["has_protected_hate"]):
        reasons.append(f"Chứa từ ngữ miệt thị nhóm bảo vệ ({', '.join(row['t1_hits'])})")
    if int(row["has_personal_insult"]):
        reasons.append(f"Chứa từ lăng mạ / công kích cá nhân ({', '.join(row['t2_hits'])})")
    if int(row["has_political_slang"]):
        reasons.append(f"Chứa từ lóng / chụp mũ chính trị Ấn Độ ({', '.join(row['t3_hits'])})")
    if int(row["is_hinglish"]):
        reasons.append(f"Có pha trộn tiếng Hindi chữ Latin (tỷ lệ từ tiếng Anh = {row['english_ratio']:.2f})")
    if int(row["is_negative_sentiment"]):
        reasons.append(f"Sắc thái cảm xúc tiêu cực (TextBlob polarity = {row['tb_polarity']:+.2f})")
    if not reasons:
        return "Không phát hiện từ khóa miệt thị, lăng mạ, chụp mũ chính trị hay tín hiệu cảm xúc tiêu cực."
    return " · ".join(reasons) + "."


def _set_threshold(val: float) -> None:
    st.session_state["threshold"] = float(val)


def _set_tweet_input(val: str) -> None:
    st.session_state["tweet_input"] = val


def _clear_tweet_input() -> None:
    st.session_state["tweet_input"] = ""


def render_masthead(art: dict, threshold: float) -> None:
    model_name = html.escape(str(art["model_name"]))
    aux_scale = float(art["aux_scale"])
    default_thr = float(art["threshold"])

    shield_svg = (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/>'
        "</svg>"
    )

    st.markdown(
        f"""
<div class="masthead">
  <div class="masthead-top">
    <div class="masthead-brand">
      <div class="masthead-icon">{shield_svg}</div>
      <div>
        <div class="masthead-eyebrow">Phân tích ngôn từ thù ghét · Bầu cử Ấn Độ 2019</div>
        <h1 class="masthead-title">Phân loại Tweet Phản cảm</h1>
        <div class="masthead-sub">Suy luận thời gian thực trên văn bản tiếng Anh &amp; Hinglish với hiệu chỉnh xác suất Platt Scaling</div>
      </div>
    </div>
  </div>
  <div class="spec-strip">
    <div class="spec-pill"><span>Mô hình</span><strong>{model_name}</strong></div>
    <div class="spec-pill"><span>Đặc trưng</span><strong>TF-IDF (word 1-2 + char_wb 3-4) + 4 Aux (scale={aux_scale})</strong></div>
    <div class="spec-pill"><span>Ngưỡng OOF</span><strong>{default_thr:.4f}</strong></div>
    <div class="spec-pill"><span>Ngưỡng đang áp dụng</span><strong>{threshold:.2%} ({threshold:.4f})</strong></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(art: dict, default_thr: float) -> float:
    with st.sidebar:
        st.markdown("## ⚙️ Cấu hình suy luận")
        st.caption("Điều chỉnh ngưỡng quyết định để cân bằng giữa độ phủ (Recall) và độ chính xác (Precision).")

        threshold = st.slider(
            "Ngưỡng phân loại P(Offensive)",
            min_value=0.02,
            max_value=0.95,
            step=0.01,
            key="threshold",
        )

        st.markdown('<div class="sb-section-title">Chọn nhanh ngưỡng</div>', unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        p1.button("Nhạy (0.10)", **_STRETCH, on_click=_set_threshold, args=(0.10,))
        p2.button("Tối ưu F1", **_STRETCH, on_click=_set_threshold, args=(round(default_thr, 4),))
        p3, p4 = st.columns(2)
        p3.button("Chặt (0.35)", **_STRETCH, on_click=_set_threshold, args=(0.35,))
        p4.button("Rất chặt (0.50)", **_STRETCH, on_click=_set_threshold, args=(0.50,))

        st.markdown('<div class="sb-section-title">Hệ quy chiếu nhãn</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="sb-label-card danger">
  <div class="sb-label-head">1 — Phản cảm / Công kích</div>
  <div class="sb-label-desc">Lăng mạ cá nhân, chụp mũ độc hại, chửi thề Anh/Hinglish hoặc miệt thị nhóm bảo vệ.</div>
</div>
<div class="sb-label-card safe">
  <div class="sb-label-head">0 — Không phản cảm</div>
  <div class="sb-label-desc">Tin tức thời sự, khẩu hiệu, bình luận trung tính hoặc chỉ trích chính sách hợp lệ.</div>
</div>
            """,
            unsafe_allow_html=True,
        )

        model_name = html.escape(str(art["model_name"]))
        st.markdown(
            f"""
<div class="sb-meta-card">
  <div class="sb-meta-row"><span class="sb-meta-k">Kiến trúc</span><span class="sb-meta-v">{model_name}</span></div>
  <div class="sb-meta-row"><span class="sb-meta-k">Ngưỡng chuẩn B6</span><span class="sb-meta-v">{default_thr:.4f}</span></div>
  <div class="sb-meta-row"><span class="sb-meta-k">Hệ số cột phụ</span><span class="sb-meta-v">{art['aux_scale']}</span></div>
  <div class="sb-meta-row"><span class="sb-meta-k">Hiệu chỉnh</span><span class="sb-meta-v">Platt Scaling</span></div>
</div>
            """,
            unsafe_allow_html=True,
        )
    return float(threshold)


def render_tab_single(art: dict, threshold: float) -> None:
    st.markdown('<div class="section-kicker">Chọn nhanh mẫu kiểm thử</div>', unsafe_allow_html=True)
    col_ex = st.columns(len(EXAMPLES))
    for col, (label, txt) in zip(col_ex, EXAMPLES.items()):
        col.button(label, **_STRETCH, on_click=_set_tweet_input, args=(txt,), key=f"ex_{label}")

    tweet_text = st.text_area(
        "Nội dung tweet (tiếng Anh hoặc Hinglish):",
        key="tweet_input",
        height=110,
        placeholder="Nhập hoặc dán nội dung tweet cần kiểm tra tại đây...",
    )

    n_chars = len(tweet_text)
    n_words_raw = len(tweet_text.split())
    act_l, act_m, act_r = st.columns([4, 1.5, 1.2])
    with act_l:
        st.caption(f"Độ dài văn bản: **{n_words_raw} từ** · **{n_chars} ký tự** (tự động cập nhật kết quả khi thay đổi)")
    with act_m:
        analyze_clicked = st.button("Phân tích Tweet", type="primary", **_STRETCH)
    with act_r:
        st.button("Xóa nội dung", **_STRETCH, on_click=_clear_tweet_input)

    if not tweet_text.strip():
        if analyze_clicked:
            st.warning("Vui lòng nhập nội dung tweet trước khi phân tích.")
        else:
            st.info("Nhập nội dung hoặc chọn một mẫu phía trên để xem phân tích chi tiết.")
        return

    res_df = predict_texts([tweet_text], art, threshold)
    row = res_df.iloc[0]
    prob = float(row["xac_suat_phan_cam"])
    pred = int(row["du_doan_is_offensive"])
    delta_thr = prob - threshold

    card_cls = "is-off" if pred == 1 else "is-safe"
    pill_cls = "off" if pred == 1 else "safe"
    pill_txt = "NHÃN 1 · PHẢN CẢM / CÔNG KÍCH" if pred == 1 else "NHÃN 0 · KHÔNG PHẢN CẢM"
    verdict_title = "Phát hiện nội dung Phản cảm / Công kích" if pred == 1 else "Nội dung An toàn / Chỉ trích hợp lệ"
    delta_txt = (
        f"Vượt ngưỡng quyết định +{abs(delta_thr):.2%}"
        if delta_thr >= 0
        else f"Thấp hơn ngưỡng quyết định -{abs(delta_thr):.2%}"
    )

    prob_pct = min(max(prob * 100.0, 0.0), 100.0)
    thr_pct = min(max(threshold * 100.0, 2.0), 98.0)

    st.markdown(
        f"""
<div class="verdict-card {card_cls}">
  <div class="verdict-grid">
    <div>
      <span class="status-pill {pill_cls}">{pill_txt}</span>
      <h2 class="verdict-title">{verdict_title}</h2>
      <div class="verdict-sub">{delta_txt} (ngưỡng hiện tại {threshold:.2%})</div>
    </div>
    <div class="gauge-box">
      <div class="gauge-top">
        <span class="gauge-label">Xác suất P(Offensive)</span>
        <span class="gauge-val {pill_cls}">{prob:.2%}</span>
      </div>
      <div class="gauge-track">
        <div class="gauge-fill {pill_cls}" style="width: {prob_pct:.2f}%;"></div>
        <div class="gauge-thr" style="left: {thr_pct:.2f}%;" data-thr="Ngưỡng {threshold:.1%}"></div>
      </div>
      <div class="gauge-scale"><span>0%</span><span>50%</span><span>100%</span></div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    highlighted = highlight_tweet_html(
        tweet_text,
        row["t1_hits"],
        row["t2_hits"],
        row["t3_hits"],
        row["ref_hits"],
    )
    st.markdown(
        f"""
<div class="preview-card">
  <div class="section-kicker">Phân tích từ khóa trên văn bản gốc</div>
  <div class="preview-text">{highlighted}</div>
  <div class="legend-row">
    <span class="legend-item"><span class="dot" style="background:var(--danger);"></span>Miệt thị nhóm bảo vệ (T1)</span>
    <span class="legend-item"><span class="dot" style="background:var(--orange);"></span>Lăng mạ cá nhân (T2)</span>
    <span class="legend-item"><span class="dot" style="background:var(--warn);"></span>Chụp mũ chính trị (T3)</span>
    <span class="legend-item"><span class="dot" style="background:var(--ref);"></span>Từ khóa thời sự tách nhiễu (Ref)</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    lang_badge = "Hinglish / Đa ngữ" if int(row["is_hinglish"]) else "Thuần tiếng Anh"
    pol = float(row["tb_polarity"])
    if pol < -0.05:
        pol_badge = "Tiêu cực"
        pol_cls = "danger"
    elif pol > 0.05:
        pol_badge = "Tích cực"
        pol_cls = "safe"
    else:
        pol_badge = "Trung tính"
        pol_cls = "accent"

    st.markdown(
        f"""
<div class="kpi-grid-3">
  <div class="kpi-card">
    <div class="kpi-label">Xác suất hiệu chỉnh (Platt)</div>
    <div class="kpi-value {pill_cls}">{prob:.2%}</div>
    <div class="kpi-foot">Điểm ngưỡng so sánh: {threshold:.2%}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Ngôn ngữ &amp; Độ dài</div>
    <div class="kpi-value text-mode">{lang_badge}</div>
    <div class="kpi-foot">Tỷ lệ tiếng Anh: {row['english_ratio']:.2f} · {int(row['n_words'])} từ chuẩn hóa</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Cảm xúc TextBlob</div>
    <div class="kpi-value {pol_cls}">{pol:+.2f}</div>
    <div class="kpi-foot">Phân cực sắc thái: {pol_badge}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    signals = [
        {
            "key": "has_protected_hate",
            "title": "Miệt thị nhóm bảo vệ",
            "val": int(row["has_protected_hate"]),
            "desc": "Tôn giáo, chủng tộc, giới tính hoặc đẳng cấp.",
            "chips": row["t1_hits"],
            "tone": "danger",
        },
        {
            "key": "has_personal_insult",
            "title": "Lăng mạ cá nhân",
            "val": int(row["has_personal_insult"]),
            "desc": "Từ ngữ chửi thề, xúc phạm Anh & Hinglish.",
            "chips": row["t2_hits"],
            "tone": "danger",
        },
        {
            "key": "has_political_slang",
            "title": "Chụp mũ chính trị",
            "val": int(row["has_political_slang"]),
            "desc": "Từ lóng công kích bầu cử Ấn Độ 2019.",
            "chips": row["t3_hits"],
            "tone": "warn",
        },
        {
            "key": "is_hinglish",
            "title": "Pha trộn Hinglish",
            "val": int(row["is_hinglish"]),
            "desc": "Kích hoạt khi tỷ lệ tiếng Anh < 0.70.",
            "chips": [f"en={row['english_ratio']:.2f}"],
            "tone": "teal",
        },
        {
            "key": "is_negative_sentiment",
            "title": "Cảm xúc tiêu cực",
            "val": int(row["is_negative_sentiment"]),
            "desc": "Kích hoạt khi TextBlob polarity < 0.",
            "chips": [f"pol={row['tb_polarity']:+.2f}"],
            "tone": "warn",
        },
    ]

    cards_html = []
    for sig in signals:
        active = sig["val"] == 1
        card_state = f"active-{sig['tone']}" if active else ""
        badge_cls = f"on-{sig['tone']}" if active else "off"
        badge_lbl = "1 · KÍCH HOẠT" if active else "0 · KHÔNG"
        chips_html = "".join(f'<span class="chip">{html.escape(str(c))}</span>' for c in sig["chips"])
        if not chips_html:
            chips_html = '<span class="chip">Không khớp</span>'
        cards_html.append(
            f'<div class="sig-card {card_state}">'
            f'<span class="sig-badge {badge_cls}">{badge_lbl}</span>'
            f'<div class="sig-title">{html.escape(sig["title"])}</div>'
            f'<div class="sig-key">{html.escape(sig["key"])}</div>'
            f'<div class="sig-desc">{html.escape(sig["desc"])}</div>'
            f'<div class="sig-chips">{chips_html}</div>'
            f"</div>"
        )

    st.markdown('<div class="section-kicker">Chẩn đoán 5 đặc trưng nhị phân (0 / 1)</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="signal-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    summary_vi = html.escape(build_vietnamese_summary(row))
    st.markdown(
        f'<div class="synthesis-card"><strong>Tổng hợp diễn giải:</strong> {summary_vi}</div>',
        unsafe_allow_html=True,
    )

    if row["ref_hits"]:
        refs = html.escape(", ".join(row["ref_hits"]))
        st.markdown(
            f'<div class="ref-note"><strong>Lưu ý tách nhiễu thời sự:</strong> Xuất hiện từ khóa an ninh/thời sự (<code>{refs}</code>). Hệ thống tách nhóm này khỏi bộ kích hoạt tự động để tránh gán nhầm tin tức thành thù ghét.</div>',
            unsafe_allow_html=True,
        )

    with st.expander("Xem bảng đặc trưng chi tiết (Technical View)"):
        aux_table = pd.DataFrame([
            {"Cột phụ": "has_protected_hate", "Giá trị (0/1)": int(row["has_protected_hate"]), "Ý nghĩa": "Khớp từ miệt thị nhóm bảo vệ (tôn giáo, chủng tộc, giới tính, đẳng cấp)", "Từ khóa khớp": ", ".join(row["t1_hits"]) or "—"},
            {"Cột phụ": "has_personal_insult", "Giá trị (0/1)": int(row["has_personal_insult"]), "Ý nghĩa": "Khớp từ lăng mạ / tục tĩu cá nhân (Anh + Hinglish)", "Từ khóa khớp": ", ".join(row["t2_hits"]) or "—"},
            {"Cột phụ": "has_political_slang", "Giá trị (0/1)": int(row["has_political_slang"]), "Ý nghĩa": "Khớp từ lóng / chụp mũ chính trị Ấn Độ 2019", "Từ khóa khớp": ", ".join(row["t3_hits"]) or "—"},
            {"Cột phụ": "is_hinglish", "Giá trị (0/1)": int(row["is_hinglish"]), "Ý nghĩa": "Có dấu hiệu pha trộn tiếng Hindi chữ Latin (english_ratio < 0.7)", "Từ khóa khớp": f"english_ratio={row['english_ratio']}"},
            {"Cột phụ": "is_negative_sentiment", "Giá trị (0/1)": int(row["is_negative_sentiment"]), "Ý nghĩa": "Cảm xúc TextBlob tiêu cực (tb_polarity < 0)", "Từ khóa khớp": f"polarity={row['tb_polarity']}"},
        ])
        st.dataframe(aux_table, **_STRETCH, hide_index=True)


def render_tab_batch(art: dict, threshold: float) -> None:
    st.markdown('<div class="section-kicker">Nguồn dữ liệu đầu vào</div>', unsafe_allow_html=True)
    mode = st.radio(
        "Chọn nguồn dữ liệu:",
        ["Nhập nhiều dòng văn bản", "Tải lên file CSV"],
        horizontal=True,
        label_visibility="collapsed",
    )

    texts_to_run: list[str] = []
    if mode == "Nhập nhiều dòng văn bản":
        multi_txt = st.text_area(
            "Mỗi dòng một tweet cần phân tích:",
            value="\n".join(EXAMPLES.values()),
            height=155,
        )
        texts_to_run = [line.strip() for line in multi_txt.splitlines() if line.strip()]
    else:
        up = st.file_uploader("Chọn tệp CSV (mã hóa UTF-8)", type=["csv"])
        if up is not None:
            up_df = pd.read_csv(up)
            c_col, c_max = st.columns([2, 1])
            col_name = c_col.selectbox("Chọn cột chứa văn bản:", up_df.columns.tolist())
            max_rows = c_max.number_input(
                "Số dòng tối đa xử lý:",
                min_value=1,
                max_value=5000,
                value=min(500, max(1, len(up_df))),
            )
            texts_to_run = up_df[col_name].dropna().astype(str).head(int(max_rows)).tolist()

    b_left, b_right = st.columns([3.5, 1.5])
    with b_left:
        st.caption(f"Sẵn sàng xử lý **{len(texts_to_run)}** dòng văn bản với ngưỡng **{threshold:.2%}**.")
    with b_right:
        run_batch = st.button("Chạy phân tích hàng loạt", type="primary", **_STRETCH)

    if run_batch:
        if not texts_to_run:
            st.warning("Chưa có nội dung hợp lệ để phân tích.")
        else:
            st.session_state["batch_df"] = predict_texts(texts_to_run, art, threshold)

    if "batch_df" not in st.session_state or st.session_state["batch_df"] is None:
        st.info("Bấm **Chạy phân tích hàng loạt** để thống kê tỷ lệ phản cảm và xuất tệp CSV.")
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
<div class="kpi-grid-4">
  <div class="kpi-card">
    <div class="kpi-label">Tổng số tweet</div>
    <div class="kpi-value">{total}</div>
    <div class="kpi-foot">Ngưỡng đang áp dụng: {threshold:.2%}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Phản cảm (Nhãn 1)</div>
    <div class="kpi-value danger">{n_off}</div>
    <div class="kpi-foot">Chiếm {pct_off:.1f}% tập dữ liệu</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Không phản cảm (Nhãn 0)</div>
    <div class="kpi-value safe">{n_safe}</div>
    <div class="kpi-foot">Chiếm {pct_safe:.1f}% tập dữ liệu</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Có yếu tố Hinglish</div>
    <div class="kpi-value accent">{n_hing}</div>
    <div class="kpi-foot">Chiếm {pct_hing:.1f}% tổng số tweet</div>
  </div>
</div>
<div class="batch-bar-card">
  <div style="display:flex;justify-content:space-between;font-size:0.82rem;font-weight:600;color:var(--ink);">
    <span>Tỷ trọng phân loại</span>
    <span class="mono">{n_off} Phản cảm ({pct_off:.1f}%) · {n_safe} An toàn ({pct_safe:.1f}%)</span>
  </div>
  <div class="stacked-bar">
    <div class="stacked-off" style="width:{pct_off:.2f}%;"></div>
    <div class="stacked-safe" style="width:{pct_safe:.2f}%;"></div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    if alt is not None and total > 0:
        chart_df = batch_df[["xac_suat_phan_cam", "du_doan_is_offensive"]].copy()
        chart_df["Phân loại"] = np.where(chart_df["du_doan_is_offensive"] == 1, "Phản cảm (1)", "Không phản cảm (0)")
        hist = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, opacity=0.88)
            .encode(
                x=alt.X("xac_suat_phan_cam:Q", bin=alt.Bin(step=0.05, extent=[0, 1]), title="Xác suất P(Offensive)"),
                y=alt.Y("count():Q", title="Số lượng tweet"),
                color=alt.Color(
                    "Phân loại:N",
                    scale=alt.Scale(domain=["Không phản cảm (0)", "Phản cảm (1)"], range=["#0d7480", "#b91c1c"]),
                    legend=alt.Legend(orient="top", title=None),
                ),
                tooltip=[
                    alt.Tooltip("Phân loại:N", title="Nhãn"),
                    alt.Tooltip("count():Q", title="Số tweet"),
                ],
            )
            .properties(height=210)
        )
        thr_rule = (
            alt.Chart(pd.DataFrame({"thr": [threshold]}))
            .mark_rule(color="#1f3038", strokeDash=[5, 4], strokeWidth=2)
            .encode(x="thr:Q")
        )
        st.altair_chart((hist + thr_rule).configure_view(strokeWidth=0), **_STRETCH)

    f_col, d_col = st.columns([3.5, 1.5])
    with f_col:
        flt = st.radio(
            "Lọc nhanh kết quả:",
            ["Tất cả", "Chỉ phản cảm (1)", "Không phản cảm (0)", "Có Hinglish"],
            horizontal=True,
        )
    filtered_df = batch_df
    if flt == "Chỉ phản cảm (1)":
        filtered_df = batch_df[batch_df["du_doan_is_offensive"] == 1]
    elif flt == "Không phản cảm (0)":
        filtered_df = batch_df[batch_df["du_doan_is_offensive"] == 0]
    elif flt == "Có Hinglish":
        filtered_df = batch_df[batch_df["is_hinglish"] == 1]

    show_cols = [
        "van_ban_goc", "du_doan_is_offensive", "xac_suat_phan_cam",
        "has_protected_hate", "has_personal_insult", "has_political_slang",
        "is_hinglish", "is_negative_sentiment", "explanation_vi",
    ]
    csv_bytes = filtered_df[show_cols].to_csv(index=False).encode("utf-8-sig")
    with d_col:
        st.download_button(
            "⬇️ Tải kết quả CSV",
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
                "Xác suất P(Offensive)",
                min_value=0.0,
                max_value=1.0,
                format="%.4f",
            ),
            "has_protected_hate": st.column_config.NumberColumn("T1 (Bảo vệ)", format="%d"),
            "has_personal_insult": st.column_config.NumberColumn("T2 (Lăng mạ)", format="%d"),
            "has_political_slang": st.column_config.NumberColumn("T3 (Chính trị)", format="%d"),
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

    test_pr = "0.5198"
    test_f1 = "0.4805"
    test_detail = "Precision 44.2% · Recall 52.6%"
    pr_delta = "So với mốc TextBlob (0.0543)"
    if df_test is not None and not df_test.empty:
        r0 = df_test.iloc[0]
        test_pr = f"{float(r0['PR_AUC']):.4f}"
        test_f1 = f"{float(r0['F1']):.4f}"
        test_detail = f"Precision {float(r0['Precision']):.1%} · Recall {float(r0['Recall']):.1%}"
        if len(df_test) > 1:
            tb_pr = float(df_test.iloc[1]["PR_AUC"])
            if tb_pr > 0:
                pr_delta = f"Gấp {float(r0['PR_AUC']) / tb_pr:.1f}× mốc TextBlob ({tb_pr:.4f})"

    ai_pr = "0.6173"
    ai_f1 = "F1 47.20% trên 300 mẫu chuẩn"
    ai_kappa = "+0.2952"
    if df_ai is not None and not df_ai.empty:
        ra = df_ai.iloc[0]
        ai_pr = f"{float(ra['PR_AUC_vs_AI']):.4f}"
        ai_f1 = f"F1 {float(ra['F1_%']):.2f}% trên {int(ra['So_mau_AI'])} mẫu AI"
        ai_kappa = f"{float(ra['Cohens_Kappa_vs_AI']):+.4f}"

    kappa_foot = "Nhất quán chuẩn người/AI"
    if df_b4 is not None and not df_b4.empty:
        k_orig = float(df_b4.iloc[0]["Cohens_Kappa"])
        kappa_foot = f"Tăng từ {k_orig:+.4f} của Cardiff gốc"

    st.markdown(
        f"""
<div class="kpi-grid-4">
  <div class="kpi-card">
    <div class="kpi-label">Test PR-AUC (B6)</div>
    <div class="kpi-value accent">{test_pr}</div>
    <div class="kpi-foot">{html.escape(pr_delta)}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Test F1-score (B6)</div>
    <div class="kpi-value">{test_f1}</div>
    <div class="kpi-foot">{html.escape(test_detail)}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">AI-300 PR-AUC</div>
    <div class="kpi-value safe">{ai_pr}</div>
    <div class="kpi-foot">{html.escape(ai_f1)}</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Cohen's Kappa (AI)</div>
    <div class="kpi-value">{ai_kappa}</div>
    <div class="kpi-foot">{html.escape(kappa_foot)}</div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    view = st.radio(
        "Chọn nhóm báo cáo:",
        ["Hiệu năng & So sánh Mô hình (B6)", "Kiểm chứng Nhãn & Fine-tune (B4 & v1→v2)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Hiệu năng & So sánh Mô hình (B6)":
        st.markdown('<div class="table-card-title">1. Kết quả cuối cùng trên tập Test (B6)</div>', unsafe_allow_html=True)
        if df_test is not None:
            st.dataframe(df_test, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_ket_qua_test.csv")

        st.markdown('<div class="table-card-title">2. So sánh 4 mô hình cổ điển trên 5-fold CV (B6)</div>', unsafe_allow_html=True)
        if df_cv is not None:
            st.dataframe(df_cv, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_so_sanh_cv.csv")

        st.markdown('<div class="table-card-title">Biểu đồ đánh giá hiệu năng (B6)</div>', unsafe_allow_html=True)
        figs_b6 = [
            ("So sánh 4 mô hình trên 5-fold Cross-Validation", FIGURES_DIR / "fig_b6_so_sanh_4_mo_hinh.png"),
            ("Đường cong Precision–Recall trên tập Test", FIGURES_DIR / "fig_b6_pr_curve_test.png"),
            ("Ma trận nhầm lẫn (Confusion Matrix) tập Test", FIGURES_DIR / "fig_b6_ma_tran_nham_lan.png"),
        ]
        cols = st.columns(2)
        for idx, (cap, fpath) in enumerate(figs_b6):
            if fpath.exists():
                with cols[idx % 2]:
                    st.markdown(f'<div class="fig-caption">{html.escape(cap)}</div>', unsafe_allow_html=True)
                    st.image(str(fpath), **_STRETCH)
    else:
        st.markdown('<div class="table-card-title">1. Kiểm chứng nhãn Cardiff gốc vs Nhãn tinh chỉnh trên 300 mẫu AI (B4)</div>', unsafe_allow_html=True)
        if df_b4 is not None:
            st.dataframe(df_b4, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b4_kappa_va_nhat_quan.csv")

        st.markdown('<div class="table-card-title">2. Đánh giá chéo trên 300 mẫu chuẩn do AI gán nhãn (B6)</div>', unsafe_allow_html=True)
        if df_ai is not None:
            st.dataframe(df_ai, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_danh_gia_tren_300_mau_ai.csv")

        st.markdown('<div class="table-card-title">3. Đối chiếu Trước / Sau Fine-tune chuyên sâu (B6 v1 vs v2)</div>', unsafe_allow_html=True)
        if df_ft is not None:
            st.dataframe(df_ft, **_STRETCH, hide_index=True)
        else:
            st.warning("Chưa thấy tệp tbl_b6_so_sanh_truoc_sau_finetune.csv")

        st.markdown('<div class="table-card-title">Biểu đồ đối chiếu nhãn &amp; Fine-tune</div>', unsafe_allow_html=True)
        figs_b4 = [
            ("Cardiff gốc vs Nhãn tinh chỉnh trên 300 mẫu AI (B4)", FIGURES_DIR / "fig_b4_so_sanh_cardiff_vs_ai.png"),
            ("Trước / Sau Fine-tune chuyên sâu (B6 v1 vs v2)", FIGURES_DIR / "fig_b6_so_sanh_truoc_sau_finetune.png"),
        ]
        cols = st.columns(2)
        for idx, (cap, fpath) in enumerate(figs_b4):
            if fpath.exists():
                with cols[idx % 2]:
                    st.markdown(f'<div class="fig-caption">{html.escape(cap)}</div>', unsafe_allow_html=True)
                    st.image(str(fpath), **_STRETCH)


def render_app() -> None:
    st.set_page_config(
        page_title="Phân loại Tweet Phản cảm — Chính trị Ấn Độ 2019",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    art = load_artifacts()
    default_thr = float(art["threshold"])

    if "threshold" not in st.session_state:
        st.session_state["threshold"] = round(default_thr, 4)
    if "tweet_input" not in st.session_state:
        st.session_state["tweet_input"] = EXAMPLES["Lăng mạ Hinglish"]

    threshold = render_sidebar(art, default_thr)
    render_masthead(art, threshold)

    tab1, tab2, tab3 = st.tabs([
        "Kiểm tra 1 Tweet",
        "Phân tích hàng loạt (Batch / CSV)",
        "Báo cáo kết quả Mô hình (B3 – B6)",
    ])

    with tab1:
        render_tab_single(art, threshold)
    with tab2:
        render_tab_batch(art, threshold)
    with tab3:
        render_tab_report()


if __name__ == "__main__":
    render_app()
