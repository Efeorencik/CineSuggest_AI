"""CineSuggest AI - model değerlendirme.

Her kullanıcının etkileşimlerinin bir kısmı test için saklanır, modeller kalan
veriyle eğitilir ve saklanan filmleri ilk K öneride ne kadar yakaladıkları ölçülür.

Metrikler:
    Precision@K : önerilen K filmden kaçı test setinde?
    Recall@K    : kullanıcının test filmlerinin yüzde kaçı yakalandı?
    HitRate@K   : en az bir doğru öneri yapılan kullanıcıların oranı

Kullanım:
    python evaluate.py                 # varsayılan ayarlar
    python evaluate.py --k 10 --users 3000 --test-size 0.2
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from recommender import MODELS, load_interactions, load_movies

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def split_per_user(data: pd.DataFrame, test_size: float, min_items: int, seed: int):
    """Her kullanıcının etkileşimlerinden rastgele test_size oranında film ayırır.

    min_items'tan az etkileşimi olan kullanıcılar tamamen eğitim setinde kalır.
    """
    rng = np.random.default_rng(seed)
    data = data.assign(_r=rng.random(len(data)))
    counts = data.groupby("userId")["movieId"].transform("size")
    rank = data.groupby("userId")["_r"].rank(method="first")
    n_test = np.floor(counts * test_size).clip(lower=1)
    is_test = (counts >= min_items) & (rank <= n_test)
    train = data.loc[~is_test, ["userId", "movieId"]].reset_index(drop=True)
    test = data.loc[is_test, ["userId", "movieId"]].reset_index(drop=True)
    return train, test


def evaluate(model, test: pd.DataFrame, users: np.ndarray, k: int) -> dict:
    truth = test.groupby("userId")["movieId"].apply(set)
    precision, recall, hits = [], [], []
    for user_id in users:
        relevant = truth[user_id]
        recs = model.recommend(int(user_id), n=k)
        n_hit = len(relevant.intersection(recs))
        precision.append(n_hit / k)
        recall.append(n_hit / len(relevant))
        hits.append(n_hit > 0)
    return {
        f"Precision@{k}": float(np.mean(precision)),
        f"Recall@{k}": float(np.mean(recall)),
        f"HitRate@{k}": float(np.mean(hits)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--min-items", type=int, default=5, help="test edilecek kullanıcının en az etkileşimi")
    parser.add_argument("--users", type=int, default=3000, help="değerlendirilecek örnek kullanıcı sayısı (0 = hepsi)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    movies = load_movies()
    data, source = load_interactions()
    train, test = split_per_user(data, args.test_size, args.min_items, args.seed)

    users = test["userId"].unique()
    if args.users and len(users) > args.users:
        users = np.random.default_rng(args.seed).choice(users, args.users, replace=False)

    print(f"Kaynak       : {source}")
    print(f"Etkileşim    : {len(data):,}  (eğitim {len(train):,} / test {len(test):,})")
    print(f"Test kullanıcı: {len(users):,}\n")

    rows = []
    for name, cls in MODELS.items():
        start = time.perf_counter()
        model = cls().fit(train, movies)
        scores = evaluate(model, test, users, args.k)
        rows.append({"Model": name, **scores, "Süre (sn)": round(time.perf_counter() - start, 1)})

    results = pd.DataFrame(rows).set_index("Model")
    print(results.round(4).to_string())

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "metrics.csv"
    results.to_csv(out)
    print(f"\nSonuçlar kaydedildi: {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
