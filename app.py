"""
Enhanced Movie Recommendation System
Flask web application with login, multiple pages, and hybrid recommendation engine.
"""

from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash
from functools import wraps
import hashlib
import json
import os
import re
from datetime import datetime

app = Flask(__name__)
app.secret_key = "movieapp_secret_key_2024"

# ──────────────────────────────────────────────
#  Simple file-based user store (no DB needed)
# ──────────────────────────────────────────────
USERS_FILE = "users.json"

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE) as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ──────────────────────────────────────────────
#  Watchlist / ratings store
# ──────────────────────────────────────────────
DATA_FILE = "user_data.json"

def load_user_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE) as f:
            return json.load(f)
    return {}

def save_user_data(data):
    with open(DATA_FILE, "w") as f:
        json.dump(data, f, indent=2)

def get_user_profile(username):
    data = load_user_data()
    if username not in data:
        data[username] = {"watchlist": [], "ratings": {}, "history": []}
        save_user_data(data)
    return data[username]

def update_user_profile(username, profile):
    data = load_user_data()
    data[username] = profile
    save_user_data(data)

# ──────────────────────────────────────────────
#  Auth decorator
# ──────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "username" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ──────────────────────────────────────────────
#  Recommendation engine
# ──────────────────────────────────────────────
recommender = None

def get_recommender():
    global recommender
    if recommender is None:
        from recommender import HybridRecommender
        recommender = HybridRecommender()
    return recommender

# ──────────────────────────────────────────────
#  Routes
# ──────────────────────────────────────────────

@app.route("/")
def index():
    if "username" in session:
        return redirect(url_for("home"))
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if "username" in session:
        return redirect(url_for("home"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        users = load_users()
        if username in users and users[username]["password"] == hash_password(password):
            session["username"] = username
            session["display_name"] = users[username].get("display_name", username)
            return redirect(url_for("home"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)

@app.route("/register", methods=["GET", "POST"])
def register():
    if "username" in session:
        return redirect(url_for("home"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        display_name = request.form.get("display_name", "").strip() or username
        users = load_users()
        if not re.match(r'^[a-zA-Z0-9_]{3,20}$', username):
            error = "Username must be 3-20 alphanumeric characters."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        elif username in users:
            error = "Username already taken."
        else:
            users[username] = {
                "password": hash_password(password),
                "display_name": display_name,
                "joined": datetime.now().strftime("%Y-%m-%d")
            }
            save_users(users)
            session["username"] = username
            session["display_name"] = display_name
            return redirect(url_for("home"))
    return render_template("register.html", error=error)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/home")
@login_required
def home():
    rec = get_recommender()
    trending = rec.get_trending(10)
    top_rated = rec.get_top_rated(10)
    profile = get_user_profile(session["username"])
    # Personalised picks based on ratings
    personal = []
    if profile["ratings"]:
        top_liked = sorted(profile["ratings"].items(), key=lambda x: x[1], reverse=True)[:3]
        seen = set()
        for title, _ in top_liked:
            recs = rec.recommend(title, n=3)
            for _, row in recs.iterrows():
                t = row["title"]
                if t not in seen and t not in profile["watchlist"]:
                    personal.append(row.to_dict())
                    seen.add(t)
                if len(personal) >= 6:
                    break
            if len(personal) >= 6:
                break
    return render_template("home.html",
                           trending=trending,
                           top_rated=top_rated,
                           personal=personal,
                           profile=profile)

@app.route("/search")
@login_required
def search():
    query = request.args.get("q", "").strip()
    results = []
    if query:
        rec = get_recommender()
        results = rec.search_movies(query, n=20)
    return render_template("search.html", query=query, results=results)

@app.route("/recommend", methods=["GET", "POST"])
@login_required
def recommend_page():
    recommendations = []
    movie_name = ""
    method = "hybrid"
    if request.method == "POST":
        movie_name = request.form.get("movie_name", "").strip()
        method = request.form.get("method", "hybrid")
        if movie_name:
            rec = get_recommender()
            profile = get_user_profile(session["username"])
            if method == "content":
                recs = rec.content_recommend(movie_name, n=10)
            elif method == "popular":
                recs = rec.popularity_recommend(movie_name, n=10)
            else:
                recs = rec.recommend(movie_name, n=10,
                                     user_ratings=profile.get("ratings", {}))
            recommendations = recs.to_dict("records") if not recs.empty else []
            # Log to history
            if recommendations:
                profile = get_user_profile(session["username"])
                history_entry = {"movie": movie_name, "time": datetime.now().strftime("%Y-%m-%d %H:%M")}
                profile["history"] = ([history_entry] + profile["history"])[:20]
                update_user_profile(session["username"], profile)
    return render_template("recommend.html",
                           recommendations=recommendations,
                           movie_name=movie_name,
                           method=method)

@app.route("/movie/<path:title>")
@login_required
def movie_detail(title):
    rec = get_recommender()
    movie = rec.get_movie_info(title)
    if movie is None:
        flash("Movie not found.", "error")
        return redirect(url_for("home"))
    similar = rec.content_recommend(title, n=6)
    profile = get_user_profile(session["username"])
    in_watchlist = title in profile["watchlist"]
    user_rating = profile["ratings"].get(title, 0)
    return render_template("movie_detail.html",
                           movie=movie,
                           similar=similar.to_dict("records"),
                           in_watchlist=in_watchlist,
                           user_rating=user_rating)

@app.route("/watchlist")
@login_required
def watchlist():
    profile = get_user_profile(session["username"])
    rec = get_recommender()
    movies = []
    for title in profile["watchlist"]:
        info = rec.get_movie_info(title)
        if info:
            movies.append(info)
    return render_template("watchlist.html", movies=movies)

@app.route("/profile")
@login_required
def profile_page():
    profile = get_user_profile(session["username"])
    rec = get_recommender()
    rated_movies = []
    for title, rating in sorted(profile["ratings"].items(), key=lambda x: x[1], reverse=True):
        info = rec.get_movie_info(title)
        if info:
            info["user_rating"] = rating
            rated_movies.append(info)
    users = load_users()
    user_info = users.get(session["username"], {})
    stats = {
        "watchlist_count": len(profile["watchlist"]),
        "rated_count": len(profile["ratings"]),
        "avg_rating": round(sum(profile["ratings"].values()) / len(profile["ratings"]), 1) if profile["ratings"] else 0,
        "history_count": len(profile["history"]),
        "joined": user_info.get("joined", "Unknown"),
    }
    return render_template("profile.html",
                           profile=profile,
                           rated_movies=rated_movies,
                           stats=stats,
                           history=profile.get("history", []))

# ──────────────────────────────────────────────
#  API endpoints (AJAX)
# ──────────────────────────────────────────────

@app.route("/api/watchlist/toggle", methods=["POST"])
@login_required
def toggle_watchlist():
    title = request.json.get("title", "")
    profile = get_user_profile(session["username"])
    if title in profile["watchlist"]:
        profile["watchlist"].remove(title)
        added = False
    else:
        profile["watchlist"].insert(0, title)
        added = True
    update_user_profile(session["username"], profile)
    return jsonify({"added": added, "count": len(profile["watchlist"])})

@app.route("/api/rate", methods=["POST"])
@login_required
def rate_movie():
    title = request.json.get("title", "")
    rating = int(request.json.get("rating", 0))
    if not title or rating not in range(1, 6):
        return jsonify({"error": "Invalid input"}), 400
    profile = get_user_profile(session["username"])
    profile["ratings"][title] = rating
    update_user_profile(session["username"], profile)
    return jsonify({"ok": True, "rating": rating})

@app.route("/api/autocomplete")
@login_required
def autocomplete():
    q = request.args.get("q", "").strip()
    if len(q) < 2:
        return jsonify([])
    rec = get_recommender()
    results = rec.autocomplete(q, n=8)
    return jsonify(results)

if __name__ == "__main__":
    # Pre-warm the recommender
    print("Loading recommendation engine…")
    get_recommender()
    print("Ready! Visit http://localhost:5000")
    app.run(debug=True, port=5000)
