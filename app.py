"""CineSuggest AI - Streamlit arayüzü.

Çalıştırma:
    streamlit run app.py
"""

import pandas as pd
import streamlit as st

from recommender import MODELS, GenreModel, ItemCFModel, PopularityModel, load_interactions, load_movies

st.set_page_config(page_title="CineSuggest AI", page_icon="🎬", layout="wide")

N_RECS = 10
DEFAULT_USER = 1741


@st.cache_data(show_spinner="Veri yükleniyor...")
def get_data():
    movies = load_movies()
    data, source = load_interactions()
    return movies, data, source


@st.cache_resource(show_spinner="Modeller eğitiliyor...")
def get_models():
    movies, data, _ = get_data()
    return {name: cls().fit(data, movies) for name, cls in MODELS.items()}


def movie_table(movies: pd.DataFrame, movie_ids: list[int]) -> pd.DataFrame:
    """movieId listesini sırası korunarak gösterilecek tabloya çevirir."""
    table = movies.set_index("movieId").reindex(movie_ids).reset_index()
    table["genres"] = table["genres"].str.replace("|", ", ", regex=False)
    table["IMDb"] = "https://www.imdb.com/title/tt" + table["imdbId"].astype("Int64").astype(str).str.zfill(7) + "/"
    table.index = range(1, len(table) + 1)
    return table[["title", "genres", "IMDb"]]


def show_table(table: pd.DataFrame):
    st.dataframe(
        table,
        width="stretch",
        column_config={
            "title": "Film",
            "genres": "Türler",
            "IMDb": st.column_config.LinkColumn("IMDb", display_text="Aç"),
        },
    )


def main():
    movies, data, source = get_data()
    models = get_models()

    st.title("🎬 CineSuggest AI")
    st.caption(
        f"MovieLens 20M · {data['userId'].nunique():,} kullanıcı · "
        f"{data['movieId'].nunique():,} film · etkileşim kaynağı: {source}"
    )

    tab_user, tab_movie = st.tabs(["👤 Kullanıcıya Öneri", "🎞️ Benzer Filmler"])

    # ------------------------------------------------------------------ Kullanıcı
    with tab_user:
        left, right = st.columns([1, 2])
        with left:
            user_id = int(st.number_input("User ID", min_value=1, value=DEFAULT_USER, step=1))
            model_name = st.radio("Yöntem", list(MODELS.keys()))

        model = models[model_name]
        history = model.seen(user_id)

        with left:
            if not history:
                st.warning(
                    "Bu kullanıcının geçmişi yok (**cold start**). "
                    "En popüler filmler gösteriliyor."
                )
            else:
                st.metric("İzleme geçmişi", f"{len(history)} film")
                profile = models[GenreModel.name].genre_profile(user_id).head(5)
                st.write("**En sevdiği türler**")
                st.bar_chart(profile.rename("Pay"), horizontal=True, height=200)

        with right:
            st.subheader(f"User {user_id} için öneriler")
            if not history and not isinstance(model, PopularityModel):
                recs = models[PopularityModel.name].recommend(user_id, N_RECS)
            else:
                recs = model.recommend(user_id, N_RECS)
            show_table(movie_table(movies, recs))

            if history:
                with st.expander(f"İzleme geçmişini göster ({len(history)} film)"):
                    show_table(movie_table(movies, sorted(history)))

    # ------------------------------------------------------------------ Film
    with tab_movie:
        cf = models[ItemCFModel.name]
        known = movies[movies["movieId"].isin(cf.item_ids)].sort_values("title")
        default = known.index[known["title"].eq("Toy Story (1995)")]
        choice = st.selectbox(
            "Bir film seçin",
            known.index,
            index=int(known.index.get_loc(default[0])) if len(default) else 0,
            format_func=lambda i: known.at[i, "title"],
        )
        similar = cf.similar_movies(int(known.at[choice, "movieId"]), N_RECS)
        st.subheader(f"“{known.at[choice, 'title']}” izleyenler bunları da izledi")
        show_table(movie_table(movies, similar))


if __name__ == "__main__":
    main()
