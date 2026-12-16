import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_FEATURES = 200_000

TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
CYR = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
LAT = "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya".split()
TRANS = str.maketrans({k: v.strip("_") for k, v in zip(CYR, LAT)})


def find_file(data_dir, stem):
    data_dir = Path(data_dir)
    for name in (f"{stem}.csv.gz", f"{stem}.csv"):
        path = data_dir / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Не нашёл {stem}.csv или {stem}.csv.gz в {data_dir}")


def load_data(path):
    frame = pd.read_csv(path, dtype={"search_id": "string", "item_id": "string"})
    frame["category"] = frame["category"].astype("int32")
    frame["location_id"] = frame["location_id"].astype("int32")
    for col in ("query", "title"):
        frame[col] = frame[col].fillna("").astype(str)
    if not frame["search_id"].is_monotonic_increasing:
        frame.sort_values("search_id", kind="stable", inplace=True)
    return frame


def normalize_text(text):
    text = str(text).lower().replace("ё", "е")
    return " ".join(TOKEN_RE.findall(text))


def normalize_array(values):
    uniq = pd.unique(values)
    mapping = {v: normalize_text(v) for v in uniq}
    return np.array([mapping[v] for v in values], dtype=object)


def text_stats(frame):
    q = frame["query"].fillna("").astype(str).to_numpy()
    t = frame["title"].fillna("").astype(str).to_numpy()
    qn = normalize_array(q)
    tn = normalize_array(t)
    cols = ["q_words", "t_words", "common_words", "q_coverage", "t_coverage",
            "word_jaccard", "numbers_matched", "extra_numbers", "contains_query",
            "prefix_match", "trigram_coverage", "trigram_jaccard",
            "trigram_coverage_tr", "first_word_match"]
    out = np.zeros((len(frame), len(cols)), dtype=np.float32)
    for i in range(len(frame)):
        a, b = qn[i], tn[i]
        aw, bw = a.split(), b.split()
        aset, bset = set(aw), set(bw)
        common = len(aset & bset)
        union = len(aset | bset)
        anum, bnum = set(re.findall(r"\d+", a)), set(re.findall(r"\d+", b))
        atri = {a[j:j + 3] for j in range(len(a) - 2)}
        btri = {b[j:j + 3] for j in range(len(b) - 2)}
        tri = len(atri & btri)
        atr, btr = a.translate(TRANS), b.translate(TRANS)
        attri = {atr[j:j + 3] for j in range(len(atr) - 2)}
        bttri = {btr[j:j + 3] for j in range(len(btr) - 2)}
        ttri = len(attri & bttri)
        out[i] = (
            len(aw), len(bw), common,
            common / max(1, len(aw)), common / max(1, len(bw)), common / max(1, union),
            len(anum & bnum), len(bnum - anum),
            int(bool(a) and a in b), int(bool(a) and b.startswith(a)),
            tri / max(1, len(atri)), tri / max(1, len(atri | btri)),
            ttri / max(1, len(attri)),
            int(bool(aw) and bool(bw) and aw[0] == bw[0]),
        )
    res = pd.DataFrame(out, columns=cols, index=frame.index)
    ts = pd.Series(t, index=frame.index)
    qs = pd.Series(q, index=frame.index)
    res["q_len"] = qs.str.len().astype("float32")
    res["t_len"] = ts.str.len().astype("float32")
    res["title_query_ratio"] = res["t_len"] / (res["q_len"] + 1)
    res["title_caps"] = ts.str.count(r"[A-ZА-Я]").astype("float32")
    res["title_lower"] = ts.str.count(r"[a-zа-я]").astype("float32")
    res["title_digits"] = ts.str.count(r"\d").astype("float32")
    res["title_latin"] = ts.str.count(r"[A-Za-z]").astype("float32")
    res["title_punct"] = ts.str.count(r"[^0-9A-Za-zА-Яа-яЁё\s]").astype("float32")
    res["title_new"] = ts.str.contains(r"нов", case=False, regex=True).astype("float32")
    res["title_original"] = ts.str.contains(r"оригинал", case=False, regex=True).astype("float32")
    return res


def fit_tfidf(frame):
    texts = pd.unique(pd.concat([frame["query"], frame["title"]], ignore_index=True))
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=MAX_FEATURES, dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2,
                           max_features=MAX_FEATURES, dtype=np.float32)
    word.fit(texts)
    char.fit(texts)
    print("tfidf vocab:", len(word.vocabulary_), len(char.vocabulary_))
    return word, char


def tfidf_similarity(frame, vectorizer, batch=100_000):
    q = frame["query"].fillna("").to_numpy()
    t = frame["title"].fillna("").to_numpy()
    out = np.empty(len(frame), dtype=np.float32)
    for start in range(0, len(frame), batch):
        end = min(start + batch, len(frame))
        qv = vectorizer.transform(q[start:end])
        tv = vectorizer.transform(t[start:end])
        out[start:end] = np.asarray(qv.multiply(tv).sum(axis=1)).ravel()
    return out


def add_group_features(df):
    df = df.copy()
    df["price_log"] = np.log1p(df["price"].clip(lower=0)).astype("float32")
    df["user_watched"] = (df["user_item_views_7d"].fillna(0) > 0).astype("int8")
    for col in ("user_views_7d", "user_item_views_7d", "user_logcat_views_7d",
                "user_logcat_median_view_price_7d"):
        df[col.replace("_7d", "") + "_log"] = np.log1p(df[col].clip(lower=0)).astype("float32")
    df["age_hours"] = (df["item_age_days"] * 24).astype("float32")
    df["age_vs_user_hours"] = (df["age_hours"] - df["user_logcat_hours_since_view"]).astype("float32")
    df["budget_distance"] = df["price_vs_user_logcat_median_7d"].abs().astype("float32")
    df["same_title_count"] = df.groupby(["search_id", "title"], sort=False)["item_id"].transform("size").astype("int32")
    df["same_price_count"] = df.groupby(["search_id", "price"], sort=False)["item_id"].transform("size").astype("int32")

    g = df.groupby("search_id", sort=False)
    df["group_size"] = g["item_id"].transform("size").astype("int32")

    df["pctr_rank"] = g["pctr"].rank(pct=True).astype("float32")
    df["pctr_gap_max"] = (df["pctr"] - g["pctr"].transform("max")).astype("float32")
    df["pctr_gap_mean"] = (df["pctr"] - g["pctr"].transform("mean")).astype("float32")
    pctr_std = g["pctr"].transform("std")
    df["pctr_std"] = pctr_std.astype("float32")
    df["pctr_z"] = ((df["pctr"] - g["pctr"].transform("mean")) / pctr_std.replace(0, np.nan)).astype("float32")
    df["pctr_share"] = (df["pctr"] / g["pctr"].transform("sum").replace(0, np.nan)).astype("float32")
    df["pctr_max_ratio"] = (g["pctr"].transform("max") / df["pctr"].replace(0, np.nan)).astype("float32")

    df["price_rank"] = g["price"].rank(pct=True).astype("float32")
    df["price_delta_median"] = (df["price_log"] - g["price_log"].transform("median")).astype("float32")
    df["price_min_gap"] = (df["price_log"] - g["price_log"].transform("min")).astype("float32")
    df["price_max_gap"] = (df["price_log"] - g["price_log"].transform("max")).astype("float32")
    price_std = g["price_log"].transform("std")
    df["price_std"] = price_std.astype("float32")
    df["price_z"] = ((df["price_log"] - g["price_log"].transform("mean")) / price_std.replace(0, np.nan)).astype("float32")
    df["price_abs_z"] = df["price_z"].abs().astype("float32")

    df["age_rank"] = g["item_age_days"].rank(pct=True).astype("float32")
    df["age_delta_median"] = (df["item_age_days"] - g["item_age_days"].transform("median")).astype("float32")

    df["budget_rank"] = g["budget_distance"].rank(pct=True).astype("float32")
    df["budget_delta_mean"] = (df["budget_distance"] - g["budget_distance"].transform("mean")).astype("float32")
    df["budget_min_gap"] = (df["budget_distance"] - g["budget_distance"].transform("min")).astype("float32")
    return df


def add_text_group_features(df):
    for col in ("tfidf_word_similarity", "tfidf_char_similarity", "q_coverage",
                "common_words", "trigram_coverage", "trigram_coverage_tr"):
        g = df.groupby("search_id", sort=False)[col]
        df[col + "_rank"] = g.rank(pct=True).astype("float32")
        df[col + "_delta"] = (df[col] - g.transform("mean")).astype("float32")
    return df


def build_features(frame, vectorizers=None):
    t0 = time.time()
    if vectorizers is None:
        vectorizers = fit_tfidf(frame)
    text = text_stats(frame)
    frame = pd.concat([frame, text], axis=1)
    frame["tfidf_word_similarity"] = tfidf_similarity(frame, vectorizers[0])
    frame["tfidf_char_similarity"] = tfidf_similarity(frame, vectorizers[1])
    frame = add_group_features(frame)
    frame = add_text_group_features(frame)
    frame.drop(columns=["query", "title"], inplace=True)
    print("features", frame.shape, f"{time.time() - t0:.0f}s")
    return frame, vectorizers


BASE_FEATURES = [
    "pctr", "price_log", "item_age_days", "user_known", "user_history_present",
    "user_views_log", "user_item_views_log", "user_logcat_views_log",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_log",
    "price_vs_user_logcat_median_7d", "user_watched", "budget_distance",
    "age_hours", "age_vs_user_hours",
]
GROUP_FEATURES = [
    "group_size", "same_title_count", "same_price_count",
    "pctr_rank", "pctr_gap_max", "pctr_gap_mean", "pctr_std", "pctr_z",
    "pctr_share", "pctr_max_ratio",
    "price_rank", "price_delta_median", "price_min_gap", "price_max_gap",
    "price_std", "price_z", "price_abs_z",
    "age_rank", "age_delta_median",
    "budget_rank", "budget_delta_mean", "budget_min_gap",
]
TEXT_FEATURES = [
    "q_len", "t_len", "q_words", "t_words", "common_words", "q_coverage", "t_coverage",
    "word_jaccard", "numbers_matched", "extra_numbers", "contains_query", "prefix_match",
    "trigram_coverage", "trigram_jaccard", "trigram_coverage_tr", "first_word_match",
    "title_caps", "title_lower", "title_digits", "title_latin", "title_punct",
    "title_new", "title_original", "title_query_ratio",
    "tfidf_word_similarity", "tfidf_char_similarity",
]
TEXT_REL_FEATURES = [
    col + suffix
    for col in ("tfidf_word_similarity", "tfidf_char_similarity", "q_coverage",
                "common_words", "trigram_coverage", "trigram_coverage_tr")
    for suffix in ("_rank", "_delta")
]
FEATURES = BASE_FEATURES + GROUP_FEATURES + TEXT_FEATURES + TEXT_REL_FEATURES + ["category", "location_id"]
CAT_FEATURES = ["category", "location_id"]
assert len(FEATURES) == len(set(FEATURES)), "дубли в списке признаков"
