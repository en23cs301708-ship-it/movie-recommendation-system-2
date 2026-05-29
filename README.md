# 🎬 CineMatch — Enhanced Movie Recommendation System

A full-featured Flask web application with user authentication, multiple pages,
and a hybrid AI recommendation engine built on the TMDB 5000 dataset.

---

## 📂 Project Structure

```
movie_app/
├── app.py               ← Flask app, routes, auth
├── recommender.py       ← Hybrid recommendation engine
├── requirements.txt     ← Python dependencies
├── users.json           ← Auto-created: user accounts
├── user_data.json       ← Auto-created: watchlists & ratings
├── tmdb_5000_movies.csv ← ⚠️ You must place this here
└── templates/
    ├── base.html        ← Layout with navigation
    ├── login.html       ← Login page
    ├── register.html    ← Register page
    ├── home.html        ← Dashboard
    ├── recommend.html   ← Recommendation page
    ├── search.html      ← Search page
    ├── movie_detail.html ← Movie detail + rating
    ├── watchlist.html   ← User watchlist
    └── profile.html     ← User profile & history
```

---

## ⚙️ Setup

### 1. Get the dataset

Download `tmdb_5000_movies.csv` from Kaggle:
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

Place it inside the `movie_app/` folder.

### 2. Install dependencies

```bash
cd movie_app
pip install -r requirements.txt
```

### 3. Run the app

```bash
python app.py
```

Then open: **http://localhost:5000**

The first run takes ~10 seconds to build the TF-IDF matrix (~4,800 movies).

---

## 🎯 Features

### Authentication
- Register / Login / Logout
- Secure SHA-256 password hashing
- Session-based auth with login-required routes

### Pages
| Page | URL | Description |
|------|-----|-------------|
| Login | `/login` | Cinematic login page |
| Register | `/register` | Account creation |
| Home | `/home` | Trending, top-rated, personalised picks |
| Recommend | `/recommend` | Enter a movie, choose algorithm, get 10 results |
| Search | `/search` | Full-text search by title/genre/overview |
| Movie Detail | `/movie/<title>` | Full info, rating, watchlist, similar movies |
| Watchlist | `/watchlist` | Saved movies |
| Profile | `/profile` | Stats, rated movies, search history |

### Recommendation Engine (3 modes)

| Mode | Algorithm | Description |
|------|-----------|-------------|
| **Content Only** | TF-IDF + Cosine Similarity | Pure content similarity on overview + genres + keywords + cast + director |
| **Content + Quality** | TF-IDF + Bayesian WR | Content re-ranked by Bayesian weighted rating |
| **Hybrid (default)** | TF-IDF + WR + Popularity + User Boost | All of the above + personalisation from your ratings |

### Personalisation
- Rate movies 1–5 stars on the detail page
- Hybrid mode boosts recommendations matching genres/directors you've highly rated
- Profile page shows your rating history and average

---

## 🔧 Technical Details

- **Backend**: Flask 3 (Python)
- **ML**: scikit-learn TfidfVectorizer + cosine_similarity
- **Features**: overview + genres (×2 weight) + keywords + cast + director (×2 weight)
- **Storage**: JSON files (no database required)
- **Auth**: SHA-256 hashed passwords, Flask sessions
- **UI**: Vanilla HTML/CSS/JS, Google Fonts (Bebas Neue + DM Sans), dark cinema theme
