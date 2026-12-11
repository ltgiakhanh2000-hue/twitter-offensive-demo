"""Ứng dụng Web Streamlit độc lập phân loại Tweet phản cảm (Chính trị Ấn Độ 2019)."""

from collections import Counter
import gzip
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

    # 1. Word TF-IDF (ngram 1-2, sublinear_tf=True, l2 norm)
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

    # 2. Char_wb TF-IDF (ngram 3-4, sublinear_tf=True, l2 norm)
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

    # 3. Auxiliary features + Platt scaling calibration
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


def render_app():
    st.set_page_config(
        page_title="Phân loại Tweet Phản cảm — Chính trị Ấn Độ 2019",
        page_icon="🛡️",
        layout="wide",
    )

    art = load_artifacts()
    default_thr = float(art["threshold"])

    st.title("🛡️ Phân loại Tweet Phản cảm (Chính trị Ấn Độ 2019)")
    st.caption(
        f"Mô hình chính: **{art['model_name']}** | Đặc trưng: `TF-IDF (word 1-2 custom stopwords + char_wb 3-4) + 4 cột phụ thuần văn bản (scale={art['aux_scale']})` | Đã hiệu chỉnh xác suất (Platt Scaling)."
    )

    with st.sidebar:
        st.header("⚙️ Cấu hình suy luận")
        threshold = st.slider(
            "Ngưỡng phân loại (mặc định = ngưỡng tối ưu F1 trên OOF)",
            min_value=0.02,
            max_value=0.95,
            value=round(default_thr, 4),
            step=0.01,
        )
        st.info(f"Ngưỡng chuẩn từ B6 (OOF): **{default_thr:.4f}**")
        st.markdown(
            "**Ý nghĩa nhãn mục tiêu (`is_offensive`):**\n"
            "- **`1` (Phản cảm / Công kích):** Lăng mạ cá nhân, chụp mũ độc hại, chửi thề Anh/Hinglish hoặc thù ghét nhóm bảo vệ.\n"
            "- **`0` (Không phản cảm):** Tin tức, khẩu hiệu, bình luận trung tính hoặc chỉ trích chính sách hợp lệ."
        )

    tab1, tab2, tab3 = st.tabs([
        "🔍 Kiểm tra 1 Tweet",
        "📊 Phân tích hàng loạt (Batch / CSV)",
        "📈 Báo cáo kết quả Mô hình",
    ])

    EXAMPLES = {
        "Tin tức trung tính": "india shoots down live satellite orbit joins elite group nations have such capability modi",
        "Chỉ trích chính sách hợp lệ": "demonetization damaged small businesses and youth still want jobs modi govt must answer",
        "Lăng mạ tiếng Anh": "you idiots and morons keep barking lies shameless modi govt",
        "Lăng mạ Hinglish (Hindi chữ Latin)": "pappu chutiya aur chowkidar chor hai sab milkar desh loot rahe hain",
        "Thù ghét nhóm tôn giáo/chủng tộc": "pro pakistani jihadi mullahs and anti national traitors want break india",
    }

    with tab1:
        st.subheader("Nhập nội dung Tweet cần kiểm tra")
        col_ex = st.columns(len(EXAMPLES))
        for col, (label, txt) in zip(col_ex, EXAMPLES.items()):
            if col.button(label, use_container_width=True):
                st.session_state["tweet_input"] = txt

        tweet_text = st.text_area(
            "Nội dung tweet (tiếng Anh hoặc Hinglish):",
            value=st.session_state.get("tweet_input", EXAMPLES["Lăng mạ Hinglish (Hindi chữ Latin)"]),
            height=100,
        )

        if st.button("Phân tích Tweet", type="primary"):
            if not tweet_text.strip():
                st.warning("Vui lòng nhập nội dung tweet.")
            else:
                res_df = predict_texts([tweet_text], art, threshold)
                row = res_df.iloc[0]
                prob = float(row["xac_suat_phan_cam"])
                pred = int(row["du_doan_is_offensive"])

                c1, c2, c3 = st.columns(3)
                if pred == 1:
                    c1.error("**Kết luận: `1` — PHẢN CẢM / CÔNG KÍCH**")
                else:
                    c1.success("**Kết luận: `0` — KHÔNG PHẢN CẢM**")
                c2.metric("Xác suất P(Offensive)", f"{prob:.2%}", delta=f"Ngưỡng: {threshold:.2%}")
                c3.metric("Tỷ lệ tiếng Anh / Số từ", f"{row['english_ratio']:.2f} ({row['n_words']} từ)")

                st.markdown("#### Diễn giải 5 cột phụ nhị phân (`0/1`)")
                aux_table = pd.DataFrame([
                    {"Cột phụ": "has_protected_hate", "Giá trị (0/1)": int(row["has_protected_hate"]), "Ý nghĩa": "Khớp từ miệt thị nhóm bảo vệ (tôn giáo, chủng tộc, giới tính, đẳng cấp)", "Từ khóa khớp": ", ".join(row["t1_hits"]) or "—"},
                    {"Cột phụ": "has_personal_insult", "Giá trị (0/1)": int(row["has_personal_insult"]), "Ý nghĩa": "Khớp từ lăng mạ / tục tĩu cá nhân (Anh + Hinglish)", "Từ khóa khớp": ", ".join(row["t2_hits"]) or "—"},
                    {"Cột phụ": "has_political_slang", "Giá trị (0/1)": int(row["has_political_slang"]), "Ý nghĩa": "Khớp từ lóng / chụp mũ chính trị Ấn Độ 2019", "Từ khóa khớp": ", ".join(row["t3_hits"]) or "—"},
                    {"Cột phụ": "is_hinglish", "Giá trị (0/1)": int(row["is_hinglish"]), "Ý nghĩa": "Có dấu hiệu pha trộn tiếng Hindi chữ Latin (english_ratio < 0.7)", "Từ khóa khớp": f"english_ratio={row['english_ratio']}"},
                    {"Cột phụ": "is_negative_sentiment", "Giá trị (0/1)": int(row["is_negative_sentiment"]), "Ý nghĩa": "Cảm xúc TextBlob tiêu cực (tb_polarity < 0)", "Từ khóa khớp": f"polarity={row['tb_polarity']}"},
                ])
                st.dataframe(aux_table, use_container_width=True, hide_index=True)

                st.info(f"**Giải thích tổng hợp:** {row['explanation_vi']}")
                if row["ref_hits"]:
                    st.caption(f"Lưu ý từ khóa thời sự/an ninh tách nhiễu (không tự gán nhãn thù ghét): `{', '.join(row['ref_hits'])}`")

    with tab2:
        st.subheader("Phân tích nhiều Tweet cùng lúc")
        mode = st.radio("Chọn nguồn dữ liệu:", ["Nhập nhiều dòng văn bản", "Tải lên file CSV"], horizontal=True)
        texts_to_run = []
        if mode == "Nhập nhiều dòng văn bản":
            multi_txt = st.text_area(
                "Mỗi dòng một tweet:",
                value="\n".join(EXAMPLES.values()),
                height=160,
            )
            texts_to_run = [line.strip() for line in multi_txt.splitlines() if line.strip()]
        else:
            up = st.file_uploader("Chọn tệp CSV (UTF-8)", type=["csv"])
            if up is not None:
                up_df = pd.read_csv(up)
                col_name = st.selectbox("Chọn cột chứa văn bản:", up_df.columns.tolist())
                max_rows = st.number_input("Số dòng tối đa xử lý:", min_value=1, max_value=5000, value=min(500, len(up_df)))
                texts_to_run = up_df[col_name].astype(str).head(int(max_rows)).tolist()

        if st.button("Chạy phân tích hàng loạt", type="primary") and texts_to_run:
            batch_df = predict_texts(texts_to_run, art, threshold)
            n_off = int(batch_df["du_doan_is_offensive"].sum())
            m1, m2, m3 = st.columns(3)
            m1.metric("Tổng số tweet", len(batch_df))
            m2.metric("Phản cảm (`1`)", f"{n_off} ({100*n_off/len(batch_df):.1f}%)")
            m3.metric("Có yếu tố Hinglish", int(batch_df["is_hinglish"].sum()))

            show_cols = [
                "van_ban_goc", "du_doan_is_offensive", "xac_suat_phan_cam",
                "has_protected_hate", "has_personal_insult", "has_political_slang",
                "is_hinglish", "is_negative_sentiment", "explanation_vi",
            ]
            st.dataframe(batch_df[show_cols], use_container_width=True, hide_index=True)
            csv_bytes = batch_df[show_cols].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "⬇️ Tải kết quả CSV",
                data=csv_bytes,
                file_name="ket_qua_du_doan_streamlit.csv",
                mime="text/csv",
            )

    with tab3:
        st.subheader("Kết quả đánh giá từ các notebook B3 – B6")
        tables = [
            ("1. Kiểm chứng nhãn Cardiff gốc vs Nhãn tinh chỉnh trên 300 mẫu AI (B4)", TABLES_DIR / "tbl_b4_kappa_va_nhat_quan.csv"),
            ("2. So sánh 4 mô hình cổ điển trên 5-fold CV (B6)", TABLES_DIR / "tbl_b6_so_sanh_cv.csv"),
            ("3. Kết quả cuối cùng trên tập Test (B6)", TABLES_DIR / "tbl_b6_ket_qua_test.csv"),
            ("4. Đánh giá chéo trên 300 mẫu chuẩn do AI gán nhãn (B6)", TABLES_DIR / "tbl_b6_danh_gia_tren_300_mau_ai.csv"),
            ("5. Đối chiếu Trước / Sau Fine-tune chuyên sâu (B6 v1 vs v2)", TABLES_DIR / "tbl_b6_so_sanh_truoc_sau_finetune.csv"),
        ]
        for title, path in tables:
            st.markdown(f"**{title}**")
            if path.exists():
                st.dataframe(pd.read_csv(path), use_container_width=True, hide_index=True)
            else:
                st.warning(f"Chưa thấy tệp: {path.name}")

        st.markdown("**Biểu đồ minh họa**")
        figs = [
            FIGURES_DIR / "fig_b4_so_sanh_cardiff_vs_ai.png",
            FIGURES_DIR / "fig_b6_so_sanh_4_mo_hinh.png",
            FIGURES_DIR / "fig_b6_pr_curve_test.png",
            FIGURES_DIR / "fig_b6_ma_tran_nham_lan.png",
            FIGURES_DIR / "fig_b6_so_sanh_truoc_sau_finetune.png",
        ]
        cols_fig = st.columns(2)
        for idx, fpath in enumerate(figs):
            if fpath.exists():
                cols_fig[idx % 2].image(str(fpath), use_container_width=True)


if __name__ == "__main__":
    render_app()
