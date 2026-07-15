from huggingface_hub import hf_hub_download
import polars as pl
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import os

SEED = 42
np.random.seed(SEED)

# Основные настройки эксперимента
TOP_K = 10
SUBSAMPLE = "up0.001_ip0.001"
EMB_SIZES = [16]
MAX_USERS_EVAL = 1000
ALPHA = 0.7
OUT_DIR = "output"
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_style("whitegrid")

# Скачиваем сабсэмпл VK‑LSVD и метаданные
def download_data():
    train_files = [f"subsamples/{SUBSAMPLE}/train/week_{i:02}.parquet" for i in range(10)]
    val_file = f"subsamples/{SUBSAMPLE}/validation/week_25.parquet"
    metadata_files = [
        "metadata/users_metadata.parquet",
        "metadata/items_metadata.parquet",
        "metadata/item_embeddings.npz",
    ]

    for file in train_files + [val_file] + metadata_files:
        hf_hub_download(
            repo_id="deepvk/VK-LSVD",
            repo_type="dataset",
            filename=file,
            local_dir="VK-LSVD",
        )

    return train_files, val_file

# Загружаем интеракции из parquet
def load_interactions(train_files, val_file):
    cols = [
        "user_id",
        "item_id",
        "timespent",
        "like",
        "dislike",
        "share",
        "bookmark",
        "click_on_author",
        "open_comments",
    ]

    train = pl.concat(
        [pl.scan_parquet(f"VK-LSVD/{f}").select(cols) for f in train_files]
    ).collect(engine="streaming")

    val = pl.scan_parquet(f"VK-LSVD/{val_file}").select(cols).collect(engine="streaming")

    return train, val

# Строим implicit‑таргет на основе сигналов взаимодействия
def add_target(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (
            (pl.col("timespent") / 255.0)
            + 2.0 * pl.col("like").cast(pl.Float32)
            + 1.5 * pl.col("share").cast(pl.Float32)
            + 1.5 * pl.col("bookmark").cast(pl.Float32)
            + 1.0 * pl.col("click_on_author").cast(pl.Float32)
            + 0.5 * pl.col("open_comments").cast(pl.Float32)
            - 2.0 * pl.col("dislike").cast(pl.Float32)
        ).alias("target")
    ]).filter(pl.col("target") > 0)

# Оставляем только наиболее активных пользователей
def reduce_users(train: pl.DataFrame, val: pl.DataFrame):
    top_users = (
        train.group_by("user_id")
        .len()
        .sort("len", descending=True)
        .head(MAX_USERS_EVAL)
        .select("user_id")
    )

    train = train.join(top_users, on="user_id", how="inner")
    val = val.join(top_users, on="user_id", how="inner")
    return train, val

# Готовим user/item индексы и csr‑матрицу взаимодействий
def prepare_matrix(train: pl.DataFrame, val: pl.DataFrame):
    users = train.select("user_id").unique().to_series().to_list()
    items = train.select("item_id").unique().to_series().to_list()

    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {it: i for i, it in enumerate(items)}

    train_pd = train.to_pandas()
    val_pd = val.to_pandas()

    train_pd = train_pd[train_pd["item_id"].isin(item2idx)]
    val_pd = val_pd[val_pd["item_id"].isin(item2idx) & val_pd["user_id"].isin(user2idx)]

    train_pd["u"] = train_pd["user_id"].map(user2idx)
    train_pd["i"] = train_pd["item_id"].map(item2idx)
    val_pd["u"] = val_pd["user_id"].map(user2idx)
    val_pd["i"] = val_pd["item_id"].map(item2idx)

    X = csr_matrix(
        (train_pd["target"], (train_pd["u"], train_pd["i"])),
        shape=(len(users), len(items)),
    )

    return train_pd, val_pd, X, users, items, item2idx

# Собираем множества просмотренных объектов
def build_dicts(train_pd: pd.DataFrame, val_pd: pd.DataFrame):
    val_gt = val_pd.groupby("u", sort=False)["i"].agg(list).to_dict()
    train_seen = train_pd.groupby("u", sort=False)["i"].agg(list).to_dict()
    train_seen = {k: set(v) for k, v in train_seen.items()}
    return val_gt, train_seen

# Строим матрицу контентных эмбеддингов объектов
def load_embeddings(items, item2idx):
    emb_npz = np.load("VK-LSVD/metadata/item_embeddings.npz")
    emb_item_ids = emb_npz["item_id"]
    embeddings64 = emb_npz["embedding"]

    mask = np.isin(emb_item_ids, np.array(items))
    emb_ids = emb_item_ids[mask]
    emb_vals = embeddings64[mask]

    emb_map = {item_id: emb for item_id, emb in zip(emb_ids, emb_vals)}

    item_emb = np.zeros((len(items), 64), dtype=np.float32)
    for item_id, idx in item2idx.items():
        if item_id in emb_map:
            item_emb[idx] = emb_map[item_id]

    return item_emb

# Считаем Precision@K для одного пользователя
def precision_at_k(rec, rel, k=10):
    return len(set(rec[:k]) & set(rel)) / k if k else 0.0

# Считаем Recall@K для одного пользователя
def recall_at_k(rec, rel, k=10):
    return len(set(rec[:k]) & set(rel)) / len(set(rel)) if rel else 0.0

# Считаем NDCG@K для одного пользователя
def ndcg_at_k(rec, rel, k=10):
    rel = set(rel)
    dcg = sum((1 / np.log2(idx + 2)) for idx, item in enumerate(rec[:k]) if item in rel)
    ideal = sum((1 / np.log2(i + 2)) for i in range(min(len(rel), k)))
    return dcg / ideal if ideal else 0.0

# Модель популярности
def get_pop_recommender(train_pd: pd.DataFrame, train_seen: dict):
    popular_items = train_pd.groupby("i")["target"].sum().sort_values(ascending=False).index.tolist()

    def recommend(u, k=10):
        seen = train_seen.get(u, set())
        return [i for i in popular_items if i not in seen][:k]

    return recommend

# Item‑CF
def get_item_cf_recommender(X, train_seen):
    item_sim = cosine_similarity(X.T, dense_output=False)

    def recommend(u, k=10):
        scores = np.asarray((X[u] @ item_sim).todense()).ravel()
        seen = list(train_seen.get(u, set()))
        if seen:
            scores[seen] = -np.inf
        top = np.argpartition(-scores, range(k))[:k]
        return top[np.argsort(-scores[top])].tolist()

    return recommend

# SVD‑CF
def get_svd_recommender(X, train_seen):
    svd = TruncatedSVD(n_components=32, random_state=SEED)
    U = svd.fit_transform(X)
    V = svd.components_.T

    def recommend(u, k=10):
        scores = U[u] @ V.T
        seen = list(train_seen.get(u, set()))
        if seen:
            scores[seen] = -np.inf
        top = np.argpartition(-scores, range(k))[:k]
        return top[np.argsort(-scores[top])].tolist()

    return recommend, U, V

# Профиль пользователя
def build_user_profile(u, emb, train_seen):
    seen = list(train_seen.get(u, set()))
    if not seen:
        return np.zeros(emb.shape[1], dtype=np.float32)
    return emb[seen].mean(axis=0)

# Content‑based
def get_content_recommender(emb, train_seen):
    def recommend(u, k=10):
        profile = build_user_profile(u, emb, train_seen)
        scores = cosine_similarity(profile.reshape(1, -1), emb).ravel()
        seen = list(train_seen.get(u, set()))
        if seen:
            scores[seen] = -np.inf
        top = np.argpartition(-scores, range(k))[:k]
        return top[np.argsort(-scores[top])].tolist()

    return recommend

# Hybrid 
def get_hybrid_recommender(U, V, emb, train_seen):
    def recommend(u, k=10):
        cf_scores = U[u] @ V.T
        cb_scores = cosine_similarity(build_user_profile(u, emb, train_seen).reshape(1, -1), emb).ravel()
        scores = ALPHA * cf_scores + (1 - ALPHA) * cb_scores
        seen = list(train_seen.get(u, set()))
        if seen:
            scores[seen] = -np.inf
        top = np.argpartition(-scores, range(k))[:k]
        return top[np.argsort(-scores[top])].tolist()

    return recommend


def evaluate_model(name, users_eval, val_gt, recommender):
    rows = []
    for u in users_eval:
        gt = val_gt.get(u, [])
        if not gt:
            continue
        rec = recommender(u, TOP_K)
        rows.append({
            "model": name,
            "user_idx": u,
            "precision@10": precision_at_k(rec, gt, TOP_K),
            "recall@10": recall_at_k(rec, gt, TOP_K),
            "ndcg@10": ndcg_at_k(rec, gt, TOP_K),
        })
    return pd.DataFrame(rows)

# Графики
def save_plots(summary: pd.DataFrame):
    plt.figure(figsize=(10, 4))
    tmp = summary.sort_values("ndcg@10", ascending=False)
    sns.barplot(data=tmp, x="model", y="ndcg@10")
    plt.xticks(rotation=30)
    plt.title("NDCG@10 по моделям")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/ndcg_models.png", dpi=180)
    plt.close()

    heat = summary.set_index("model")[["precision@10", "recall@10", "ndcg@10"]]
    plt.figure(figsize=(8, 4))
    sns.heatmap(heat, annot=True, fmt=".4f", cmap="YlGnBu")
    plt.title("Тепловая карта метрик")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/metrics_heatmap.png", dpi=180)
    plt.close()

    hyb = summary[summary["model"].str.startswith("hybrid_")].copy()
    if not hyb.empty:
        hyb["dim"] = hyb["model"].str.extract(r"(\d+)").astype(int)
        plt.figure(figsize=(7, 4))
        sns.lineplot(data=hyb.sort_values("dim"), x="dim", y="ndcg@10", marker="o")
        plt.title("Качество гибрида vs размерность эмбеддинга")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/hybrid_dim_curve.png", dpi=180)
        plt.close()

# Последовательный запуск шагов эксперимента
def main():
    print("1. Скачивание данных...")
    train_files, val_file = download_data()

    print("2. Загрузка interactions...")
    train, val = load_interactions(train_files, val_file)

    print("3. Построение implicit target...")
    train = add_target(train)
    val = add_target(val)

    print("4. Ограничение числа пользователей...")
    train, val = reduce_users(train, val)

    eda_summary = pd.DataFrame({
        "metric": ["train_rows", "val_rows", "train_users", "train_items", "avg_target"],
        "value": [
            train.height,
            val.height,
            train["user_id"].n_unique(),
            train["item_id"].n_unique(),
            train["target"].mean(),
        ],
    })
    eda_summary.to_csv(f"{OUT_DIR}/eda_summary.csv", index=False)

    print("5. Подготовка матрицы взаимодействий...")
    train_pd, val_pd, X, users, items, item2idx = prepare_matrix(train, val)

    print("6. Построение словарей ground truth...")
    val_gt, train_seen = build_dicts(train_pd, val_pd)
    users_eval = sorted(list(val_gt.keys()))[:MAX_USERS_EVAL]

    print("7. Загрузка эмбеддингов...")
    item_emb = load_embeddings(items, item2idx)

    print("8. Обучение моделей...")
    pop_rec = get_pop_recommender(train_pd, train_seen)
    item_cf_rec = get_item_cf_recommender(X, train_seen)
    svd_rec, U, V = get_svd_recommender(X, train_seen)

    results = []
    results.append(evaluate_model("popularity", users_eval, val_gt, pop_rec))
    results.append(evaluate_model("item_cf", users_eval, val_gt, item_cf_rec))
    results.append(evaluate_model("svd", users_eval, val_gt, svd_rec))

    for d in EMB_SIZES:
        emb = item_emb[:, :d]
        content_rec = get_content_recommender(emb, train_seen)
        hybrid_rec = get_hybrid_recommender(U, V, emb, train_seen)

        results.append(evaluate_model(f"content_{d}", users_eval, val_gt, content_rec))
        results.append(evaluate_model(f"hybrid_{d}", users_eval, val_gt, hybrid_rec))

    print("9. Сбор результатов...")
    results = pd.concat(results, ignore_index=True)

    summary = (
        results.groupby("model")[["precision@10", "recall@10", "ndcg@10"]]
        .mean()
        .reset_index()
    )
    summary["rank_by_ndcg"] = summary["ndcg@10"].rank(ascending=False, method="dense").astype(int)

    results.to_csv(f"{OUT_DIR}/user_level_metrics.csv", index=False)
    summary.to_csv(f"{OUT_DIR}/summary_metrics.csv", index=False)

    best = summary.sort_values("ndcg@10", ascending=False).iloc[0]
    findings = [{
        "finding": "best_model",
        "value": best["model"],
        "comment": "Лучшая модель по NDCG@10",
    }]

    hyb = summary[summary["model"].str.startswith("hybrid_")].copy()
    if not hyb.empty:
        hyb["dim"] = hyb["model"].str.extract(r"(\d+)").astype(int)
        best_h = hyb.sort_values("ndcg@10", ascending=False).iloc[0]
        findings.append({
            "finding": "best_hybrid_dim",
            "value": int(best_h["dim"]),
            "comment": "Лучшая размерность эмбеддинга",
        })

    pd.DataFrame(findings).to_csv(f"{OUT_DIR}/findings.csv", index=False)

    print("10. Сохранение графиков...")
    save_plots(summary)

    print("\nГотово.")
    print(summary.sort_values("ndcg@10", ascending=False))


if __name__ == "__main__":
    main()