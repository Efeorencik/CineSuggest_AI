# 🎬 CINESUGGEST AI
> **Collaborative Filtering-Based Movie Recommendation System**

CineSuggest AI is an end-to-end recommender system built on the **MovieLens 20M** dataset. Instead of simply recommending "the most popular movies" or "more of the same genre", it learns hidden patterns between users and movies (*"people who watched this also watched..."*) through item-based collaborative filtering, and compares every model against the same offline evaluation setup to prove which one actually works.

## 🛠 Tech Stack
* **Data Processing & Engineering:** Python, Pandas, NumPy
* **Machine Learning:** SciPy (sparse matrices), Item-Based Collaborative Filtering
* **Evaluation:** Precision@K, Recall@K, HitRate@K
* **Productization & UI:** Streamlit

## 🧠 Methodology & Pipeline
The project follows a 6-phase pipeline:
1. **Data Understanding:** Exploration of the MovieLens tables (`movie`, `tag`, `link`, `genome_tags`).
2. **Data Preparation:** Building a clean, de-duplicated user–movie interaction table.
3. **Baseline Modeling:** Popularity model (also used as the cold-start fallback).
4. **Content-Based Modeling:** User genre profile vs. movie genres (cosine similarity).
5. **Collaborative Filtering:** Item-based CF with user weighting and similarity tuning.
6. **Productization:** Interactive Streamlit app with personal recommendations and a "similar movies" explorer.

**Key Methodological Rules:**
* **Per-User Hold-Out Split:** For every user with at least 5 interactions, 20% of their movies are hidden as the test set; models only see the remaining 80%.
* **Separate Validation Split:** CF hyperparameters were tuned on a different random split (`seed=7`) than the one used for the reported results (`seed=42`), so the test set never influenced model choices.
* **No Repeat Recommendations:** Movies a user has already interacted with are never recommended.

## 📊 Data & Feature Design
| | Value |
| :--- | :--- |
| Users | 7,801 |
| Movies | 19,545 |
| User–Movie Interactions | 174,844 |
| Matrix Sparsity | **99.89%** |

Two characteristics of the data shaped the model design:
* **Extreme Sparsity:** The median user interacted with only **2** movies, so similarity has to be learned from very few signals.
* **"Super Users":** The most active user tagged **10,695** movies. In a plain cosine model, a handful of such users dominate every similarity score. Each user's contribution is therefore weighted by `1/√n`.
* **Popularity-Aware Similarity:** Similarity is normalized with an `alpha = 0.5` exponent instead of the classical cosine (`alpha = 1`), which over-penalizes well-known movies.

## 🚀 Model Performance
Evaluated on **2,825 test users**, top-10 recommendations per user:

| Model | Precision@10 | Recall@10 | HitRate@10 |
| :--- | :--- | :--- | :--- |
| Popularity (Baseline) | 0.031 | 0.043 | 0.191 |
| Content-Based (Genre) | 0.027 | 0.044 | 0.192 |
| **Item-Based CF (Final)** | **0.065** | **0.102** | **0.322** |

* **Insight:** Genre information alone could not beat the popularity baseline, because genres are too broad to separate one user's taste from another's. Item-CF captured real co-watching patterns: **2.1×** the baseline's precision, and at least one correct hit for **1 in 3 users**. Notably, the classical cosine version of Item-CF (HitRate 0.10) actually performed *worse* than the baseline. The user weighting and `alpha` tuning are what made collaborative filtering work on this sparse data.

## 💡 Real-World Business Value
Streaming platforms lose users who cannot find something to watch. A recommender that surfaces relevant, non-obvious titles directly supports engagement and retention.
* *Example: "Because you watched **Inception (2010)**":* the model suggests **The Prestige, Memento, Shutter Island, District 9** and **The Matrix**. It learned the Christopher Nolan and mind-bending sci-fi/thriller cluster purely from user behavior, without being given any director or plot information.
* **Cold Start:** New users with no history automatically receive a popularity-based list, so the app never shows an empty screen.

## 💻 Running the App Locally
The Streamlit app lets you pick a user ID and a model, see that user's watch history and favorite genres, get personal recommendations with IMDb links, and explore similar movies for any title.

```bash
# Clone the repository
git clone https://github.com/Efeorencik/CineSuggest_AI.git
cd CineSuggest_AI

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py

# Reproduce the model comparison (writes results/metrics.csv)
python evaluate.py
```

### Optional: Using Explicit Ratings
The reported results use **tag interactions** from `tag.csv`. The full `rating.csv` (20M ratings, ~500 MB) exceeds GitHub's file size limit and is not included. To use it, download the [MovieLens 20M dataset](https://grouplens.org/datasets/movielens/20m/) and place `rating.csv` inside `data/`. The system will automatically switch to ratings **≥ 4.0** as positive interactions. No code changes are needed, and the sparse-matrix design scales to the full 20M rows without building a movie × movie similarity matrix.

## 📁 Project Structure
```text
├── app.py                  # Streamlit dashboard
├── recommender.py          # Data loading + Popularity, Genre, Item-CF models
├── evaluate.py             # Per-user split and Precision/Recall/HitRate@K
├── results/
│   └── metrics.csv         # Latest evaluation output
├── data/                   # MovieLens CSV files
├── CineSuggest AI.ipynb    # Initial data exploration notebook
├── CineSuggest AI.pptx     # Project presentation
└── requirements.txt
```
