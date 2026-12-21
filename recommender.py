"""CineSuggest AI - öneri motoru.

Üç model içerir:
    * PopularityModel  : en çok kullanıcıya ulaşmış filmler (baseline / cold start)
    * GenreModel       : kullanıcının tür profiline göre içerik temelli öneri
    * ItemCFModel      : film-film kosinüs benzerliğine dayalı işbirlikçi filtreleme

Etkileşim kaynağı:
    * data/rating.csv varsa  -> 4.0 ve üzeri puanlar "beğeni" kabul edilir
    * yoksa data/tag.csv     -> kullanıcının etiketlediği her film bir etkileşimdir
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = Path(__file__).resolve().parent / "data"
LIKE_THRESHOLD = 4.0


# ---------------------------------------------------------------------------
# Veri yükleme
# ---------------------------------------------------------------------------
def load_movies(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Film tablosunu IMDb/TMDb linkleriyle birlikte yükler."""
    movies = pd.read_csv(data_dir / "movie.csv")
    links_path = data_dir / "link.csv"
    if links_path.exists():
        links = pd.read_csv(links_path)
        movies = movies.merge(links, on="movieId", how="left")
    movies["title"] = movies["title"].str.strip()
    return movies


def load_interactions(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, str]:
    """(userId, movieId) etkileşim tablosunu ve kaynağın adını döndürür.

    Her (kullanıcı, film) çifti yalnızca bir kez yer alır.
    """
    rating_path = data_dir / "rating.csv"
    if rating_path.exists():
        data = pd.read_csv(
            rating_path,
            usecols=["userId", "movieId", "rating"],
            dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
        )
        data = data[data["rating"] >= LIKE_THRESHOLD][["userId", "movieId"]]
        source = f"rating.csv (puan ≥ {LIKE_THRESHOLD})"
    else:
        data = pd.read_csv(
            data_dir / "tag.csv",
            usecols=["userId", "movieId"],
            dtype={"userId": "int32", "movieId": "int32"},
        )
        source = "tag.csv (etiketlenen filmler)"

    data = data.drop_duplicates().reset_index(drop=True)
    return data, source


# ---------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------
class _BaseModel:
    """Ortak yardımcılar: kullanıcı/film indeksleri ve görülen filmler."""

    name = "base"

    def fit(self, interactions: pd.DataFrame, movies: pd.DataFrame) -> "_BaseModel":
        self.movies = movies
        self.item_ids = np.sort(interactions["movieId"].unique())
        self.item_index = pd.Series(np.arange(len(self.item_ids)), index=self.item_ids)
        self.user_items = interactions.groupby("userId")["movieId"].apply(set).to_dict()
        self.popularity = (
            interactions["movieId"].value_counts().reindex(self.item_ids, fill_value=0).to_numpy()
        )
        return self

    def seen(self, user_id: int) -> set:
        return self.user_items.get(user_id, set())

    def _scores(self, user_id: int) -> np.ndarray:
        raise NotImplementedError

    def recommend(self, user_id: int, n: int = 10) -> list[int]:
        """Kullanıcının daha önce görmediği en yüksek skorlu n filmin movieId listesi."""
        scores = self._scores(user_id).astype("float64")
        # Eşitlikleri popülerlikle kır (çok küçük bir katkı)
        scores = scores + 1e-9 * self.popularity
        seen = [self.item_index[m] for m in self.seen(user_id) if m in self.item_index.index]
        scores[seen] = -np.inf
        top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
        top = top[np.argsort(-scores[top])]
        return [int(self.item_ids[i]) for i in top if np.isfinite(scores[i])]


class PopularityModel(_BaseModel):
    """Baseline: en çok farklı kullanıcının etkileşime girdiği filmler."""

    name = "Popülerlik (Baseline)"

    def _scores(self, user_id: int) -> np.ndarray:
        return self.popularity.astype("float64")


class GenreModel(_BaseModel):
    """İçerik temelli: kullanıcının tür profiline en çok uyan filmler.

    Kullanıcının izlediği filmlerdeki türlerin dağılımı (profil) çıkarılır.
    Her film, tür vektörünün bu profile kosinüs benzerliği ile puanlanır ve
    log(1 + popülerlik) ile çarpılır; böylece profile uyan filmler arasında
    bilinmeyen/çok az izlenmiş filmler en üste çıkmaz.
    """

    name = "Tür Temelli (Content-Based)"

    def fit(self, interactions, movies):
        super().fit(interactions, movies)
        genres = (
            movies.set_index("movieId")
            .reindex(self.item_ids)["genres"]
            .fillna("(no genres listed)")
            .str.get_dummies(sep="|")
        )
        genres = genres.drop(columns=["(no genres listed)"], errors="ignore")
        self.genre_names = genres.columns.to_list()
        self.genre_matrix = sparse.csr_matrix(genres.to_numpy(dtype="float32"))
        norms = np.sqrt(np.asarray(self.genre_matrix.sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        self.genre_norms = norms
        return self

    def genre_profile(self, user_id: int) -> pd.Series:
        idx = [self.item_index[m] for m in self.seen(user_id) if m in self.item_index.index]
        if not idx:
            return pd.Series(dtype="float64")
        counts = np.asarray(self.genre_matrix[idx].sum(axis=0)).ravel()
        profile = pd.Series(counts / counts.sum(), index=self.genre_names)
        return profile[profile > 0].sort_values(ascending=False)

    def _scores(self, user_id):
        profile = self.genre_profile(user_id)
        if profile.empty:
            return self.popularity.astype("float64")
        weights = profile.reindex(self.genre_names, fill_value=0).to_numpy()
        cosine = (self.genre_matrix @ weights) / self.genre_norms / np.linalg.norm(weights)
        return cosine * np.log1p(self.popularity)


class ItemCFModel(_BaseModel):
    """İşbirlikçi filtreleme: film-film benzerliği.

    score(u, j) = Σ_{i ∈ I(u)} sim(i, j)
    sim(i, j)   = Σ_v w_v² · x_vi · x_vj / (‖x_i‖ · ‖x_j‖)^alpha

    * w_v = 1 / sqrt(kullanıcının etkileşim sayısı): binlerce filme dokunan
      "süper kullanıcıların" benzerliği domine etmesini engeller.
    * alpha = 1 klasik kosinüs; alpha < 1 popüler filmleri daha az cezalandırır.
      Varsayılan 0.5, ayrı bir doğrulama bölmesinde (seed=7) seçildi.

    Film x film benzerlik matrisi hiç oluşturulmaz; skorlar (u · Xnᵀ) · Xn
    şeklinde hesaplanır. Böylece 20M puanlık veride bile bellek dostudur.
    """

    name = "İşbirlikçi Filtreleme (Item-CF)"

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha

    def fit(self, interactions, movies):
        super().fit(interactions, movies)
        user_ids = np.sort(interactions["userId"].unique())
        self.user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)
        rows = self.user_index[interactions["userId"]].to_numpy()
        cols = self.item_index[interactions["movieId"]].to_numpy()
        x = sparse.csr_matrix(
            (np.ones(len(rows), dtype="float32"), (rows, cols)),
            shape=(len(user_ids), len(self.item_ids)),
        )
        user_weight = 1.0 / np.sqrt(np.asarray(x.sum(axis=1)).ravel())
        x = (sparse.diags(user_weight) @ x).tocsr()
        norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        self.xn_t = (x @ sparse.diags(1.0 / norms**self.alpha)).T.tocsr()
        return self

    def similar_movies(self, movie_id: int, n: int = 10) -> list[int]:
        """Bir filme en benzer n film (kendisi hariç)."""
        if movie_id not in self.item_index.index:
            return []
        i = self.item_index[movie_id]
        scores = (self.xn_t @ self.xn_t[i].T).toarray().ravel()
        scores[i] = -np.inf
        top = np.argsort(-scores)[:n]
        return [int(self.item_ids[j]) for j in top if scores[j] > 0]

    def _scores(self, user_id):
        idx = [self.item_index[m] for m in self.seen(user_id) if m in self.item_index.index]
        if not idx:
            return self.popularity.astype("float64")
        # Kullanıcının filmlerinin normalize sütunlarının toplamı (1 x kullanıcı)
        u = np.asarray(self.xn_t[idx].sum(axis=0)).ravel()
        return self.xn_t @ u


MODELS = {cls.name: cls for cls in (ItemCFModel, GenreModel, PopularityModel)}
