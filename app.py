from flask import Flask, render_template, request, redirect, url_for, session, flash, g, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import pickle
import numpy as np
import random
import sqlite3
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = "learnsmart_super_secret_key_2026"

# ===============================
# Database Setup
# ===============================
DATABASE = 'users.db'
ADMIN_EMAIL = 'admin@learnsmart.ai'


def get_db():
    db = getattr(g, '_database', None)
    if db is None:
        db = g._database = sqlite3.connect(DATABASE)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
    return db


@app.teardown_appcontext
def close_connection(exception):
    db = getattr(g, '_database', None)
    if db is not None:
        db.close()


def init_db():
    """Initialize all database tables with the professional multi-table schema."""
    with app.app_context():
        db = get_db()
        cursor = db.cursor()

        # Table 1: users – Core identity, profile, auth
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                email        TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                name         TEXT NOT NULL,
                interest     TEXT,
                domain       TEXT,
                created_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_login   DATETIME
            )
        ''')

        # Table 2: bookmarks – User-saved courses
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS bookmarks (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                course_id     INTEGER NOT NULL,
                bookmarked_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, course_id)
            )
        ''')

        # Table 3: progress – Course enrollment + completion tracking
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS progress (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id      INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                course_id    INTEGER NOT NULL,
                status       TEXT CHECK(status IN ('in_progress','completed')) NOT NULL,
                started_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
                completed_at DATETIME,
                UNIQUE(user_id, course_id)
            )
        ''')

        # Table 4: reviews – Star ratings and text reviews per course
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS reviews (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                course_id   INTEGER NOT NULL,
                rating      INTEGER CHECK(rating BETWEEN 1 AND 5) NOT NULL,
                review_text TEXT,
                created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, course_id)
            )
        ''')

        # Table 5: search_logs – Query logging for admin analytics
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS search_logs (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER REFERENCES users(id) ON DELETE SET NULL,
                query         TEXT NOT NULL,
                results_count INTEGER DEFAULT 0,
                searched_at   DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        db.commit()


# Initialize DB on start (drop & recreate if schema changed)
init_db()

# ===============================
# Load trained models and data
# ===============================
courses_df = pickle.load(open("models/courses.pkl", "rb"))
tfidf = pickle.load(open("models/tfidf.pkl", "rb"))

# Normalize dataframe columns
courses_df['id'] = range(len(courses_df))
courses_df['category'] = courses_df['level']
courses_df['rating'] = 4.5  # Default rating (may be overridden by community reviews)

# Build TF-IDF matrix (cached in memory at startup)
text_series = (
    courses_df.get("description", "").fillna("").astype(str)
    + " "
    + courses_df.get("content", "").fillna("").astype(str)
)
course_matrix = tfidf.transform(text_series.tolist())

# Compute a mapping of top keywords per course for explainability
feature_names = tfidf.get_feature_names_out()


# ===============================
# Helper: Recommendation Logic
# ===============================
def recommend_courses(query, user_level=None, user_skills=None, top_n=6, return_keywords=False):
    """Return top_n recommended courses. Optionally returns matched keywords."""
    query_vec = tfidf.transform([query])
    text_scores = course_matrix.dot(query_vec.T).toarray().flatten()

    # Get matched keywords for explainability
    if return_keywords:
        query_feature_scores = query_vec.toarray().flatten()
        top_keyword_indices = query_feature_scores.argsort()[-8:][::-1]
        matched_keywords = [feature_names[i] for i in top_keyword_indices if query_feature_scores[i] > 0]
    else:
        matched_keywords = []

    final_scores = []
    for i, row in courses_df.iterrows():
        score = text_scores[i]
        if user_level and isinstance(row.get("level"), str):
            if user_level.lower() in row["level"].lower():
                score += 0.15
        if user_skills and isinstance(row.get("skills"), str):
            for skill in user_skills:
                if skill.lower() in row["skills"].lower():
                    score += 0.10
        final_scores.append(score)

    indices = np.argsort(final_scores)[-top_n:][::-1]
    recommendations = []
    for idx in indices:
        course_data = courses_df.iloc[idx].to_dict()
        if 'rating' not in course_data or not course_data['rating']:
            course_data['rating'] = round(random.uniform(4.0, 5.0), 1)
        recommendations.append(course_data)

    if return_keywords:
        return recommendations, matched_keywords
    return recommendations


def recommend_for_stage(query, target_level, top_n=2):
    """
    Recommend courses STRICTLY filtered to a single difficulty level.
    Unlike recommend_courses(), this hard-filters courses_df to only
    rows whose 'level' field matches target_level before computing any
    TF-IDF scores — so a Beginner course can never appear in an Advanced
    stage regardless of how high its topic relevance score is.
    Falls back to unfiltered recommend_courses() if no courses are found
    for the requested level.
    """
    level_lower = target_level.lower()

    # Build a boolean mask: only keep rows that contain the target level word
    level_mask = (
        courses_df['level']
        .fillna('')
        .astype(str)
        .str.lower()
        .str.contains(level_lower, na=False, regex=False)
    )
    filtered_df = courses_df[level_mask].copy().reset_index(drop=True)

    # Graceful fallback: if no courses match the level, use soft-boost version
    if filtered_df.empty:
        return recommend_courses(query, user_level=target_level, top_n=top_n)

    # Build TF-IDF matrix only for the filtered subset
    text_series = (
        filtered_df.get('description', '').fillna('').astype(str)
        + ' '
        + filtered_df.get('content', '').fillna('').astype(str)
    )
    filtered_matrix = tfidf.transform(text_series.tolist())

    # Score only within the filtered set
    query_vec  = tfidf.transform([query])
    raw_scores = filtered_matrix.dot(query_vec.T).toarray().flatten()

    # Optionally boost on skills overlap with goal query terms
    goal_terms = set(query.lower().split())
    final_scores = []
    for i, row in filtered_df.iterrows():
        score = raw_scores[i]
        if isinstance(row.get('skills'), str):
            skills_lower = row['skills'].lower()
            overlap = sum(1 for t in goal_terms if t in skills_lower)
            score += overlap * 0.05  # small relevance nudge for skill overlap
        final_scores.append(score)

    top_indices = np.argsort(final_scores)[-top_n:][::-1]
    results = []
    for idx in top_indices:
        course_data = filtered_df.iloc[idx].to_dict()
        if 'rating' not in course_data or not course_data['rating']:
            course_data['rating'] = round(random.uniform(4.0, 5.0), 1)
        results.append(course_data)

    return results


def get_course_by_id(course_id):
    """Lookup a course dict by its integer ID."""
    row = courses_df[courses_df['id'] == course_id]
    if row.empty:
        return None
    data = row.iloc[0].to_dict()
    if 'rating' not in data or not data['rating']:
        data['rating'] = round(random.uniform(4.0, 5.0), 1)
    return data


def get_user_bookmarks(user_id):
    """Return a set of course_ids bookmarked by user."""
    db = get_db()
    rows = db.execute("SELECT course_id FROM bookmarks WHERE user_id=?", (user_id,)).fetchall()
    return {r['course_id'] for r in rows}


def get_user_progress_map(user_id):
    """Return dict {course_id: status} for a user."""
    db = get_db()
    rows = db.execute("SELECT course_id, status FROM progress WHERE user_id=?", (user_id,)).fetchall()
    return {r['course_id']: r['status'] for r in rows}


def get_avg_rating(course_id):
    """Compute community average rating for a course."""
    db = get_db()
    row = db.execute(
        "SELECT AVG(rating) as avg_r, COUNT(*) as cnt FROM reviews WHERE course_id=?",
        (course_id,)
    ).fetchone()
    if row and row['cnt'] > 0:
        return round(row['avg_r'], 1), row['cnt']
    return None, 0


def login_required(f):
    """Decorator to protect routes."""
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash("Please login to access this page.", "warning")
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def admin_required(f):
    """Decorator for admin-only routes."""
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if session.get('user_email') != ADMIN_EMAIL:
            flash("Access denied. Admin only.", "danger")
            return redirect(url_for('home'))
        return f(*args, **kwargs)
    return decorated


# ===============================
# Routes – Public
# ===============================

@app.route("/")
def home():
    featured_courses = courses_df.sample(3).to_dict(orient="records")
    return render_template("home.html", featured_courses=featured_courses)


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        interest = request.form.get("interest", "")
        domain = request.form.get("domain", "")

        if not name or not email or not password:
            flash("All fields are required.", "danger")
            return render_template("register.html")

        hashed_pw = generate_password_hash(password)
        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (email, password_hash, name, interest, domain) VALUES (?, ?, ?, ?, ?)",
                (email, hashed_pw, name, interest, domain)
            )
            db.commit()
            flash("Registration Successful! Please login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Email already registered. Please login.", "danger")

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        db = get_db()
        user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["user_email"] = user["email"]
            session["user_interest"] = user["interest"]
            session["user_domain"] = user["domain"]
            session["is_admin"] = (email == ADMIN_EMAIL)

            db.execute("UPDATE users SET last_login=? WHERE id=?", (datetime.now(), user["id"]))
            db.commit()

            flash(f"Welcome back, {user['name']}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid email or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("home"))


# ===============================
# Routes – Courses
# ===============================

@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    if not query:
        return redirect(url_for("courses_list"))

    results = recommend_courses(query, top_n=12)

    # Log search query
    db = get_db()
    db.execute(
        "INSERT INTO search_logs (user_id, query, results_count) VALUES (?, ?, ?)",
        (session.get("user_id"), query, len(results))
    )
    db.commit()

    user_bookmarks = get_user_bookmarks(session.get("user_id")) if session.get("user_id") else set()
    user_progress = get_user_progress_map(session.get("user_id")) if session.get("user_id") else {}

    return render_template("courses.html", courses=results, search_query=query,
                           user_bookmarks=user_bookmarks, user_progress=user_progress)


@app.route("/courses")
def courses_list():
    level_filter = request.args.get("level", "")
    sort_by = request.args.get("sort", "")

    df = courses_df.copy()

    if level_filter:
        df = df[df['level'].str.lower().str.contains(level_filter.lower(), na=False)]

    if sort_by == "title":
        df = df.sort_values("title")
    elif sort_by == "rating":
        df = df.sort_values("rating", ascending=False)

    course_list = df.head(60).to_dict(orient="records")

    # Get all unique levels for the filter
    levels = sorted(courses_df['level'].dropna().unique().tolist())

    user_bookmarks = get_user_bookmarks(session.get("user_id")) if session.get("user_id") else set()
    user_progress = get_user_progress_map(session.get("user_id")) if session.get("user_id") else {}

    return render_template("courses.html", courses=course_list, levels=levels,
                           active_level=level_filter, active_sort=sort_by,
                           user_bookmarks=user_bookmarks, user_progress=user_progress)


@app.route("/course/<int:course_id>")
def course_detail(course_id):
    course = get_course_by_id(course_id)
    if not course:
        return "Course Not Found", 404

    # Community rating
    avg_rating, review_count = get_avg_rating(course_id)
    if avg_rating:
        course['community_rating'] = avg_rating
        course['review_count'] = review_count

    # Similar courses via ML
    title_query = course.get('title', '') + ' ' + course.get('skills', '')
    similar_courses = recommend_courses(title_query, top_n=4)
    similar_courses = [c for c in similar_courses if c['id'] != course_id][:3]

    # Reviews
    db = get_db()
    reviews = db.execute("""
        SELECT r.rating, r.review_text, r.created_at, u.name
        FROM reviews r JOIN users u ON r.user_id = u.id
        WHERE r.course_id = ? ORDER BY r.created_at DESC
    """, (course_id,)).fetchall()

    user_bookmark = course_id in get_user_bookmarks(session.get("user_id")) if session.get("user_id") else False
    user_progress = get_user_progress_map(session.get("user_id")).get(course_id) if session.get("user_id") else None

    # Check if user already reviewed
    user_review = None
    if session.get("user_id"):
        user_review = db.execute(
            "SELECT * FROM reviews WHERE user_id=? AND course_id=?",
            (session["user_id"], course_id)
        ).fetchone()

    return render_template("course_detail.html", course=course, similar_courses=similar_courses,
                           reviews=reviews, user_bookmark=user_bookmark,
                           user_progress=user_progress, user_review=user_review)


@app.route("/compare")
def compare():
    ids_str = request.args.get("ids", "")
    course_ids = []
    for i in ids_str.split(","):
        try:
            course_ids.append(int(i.strip()))
        except ValueError:
            pass
    course_ids = course_ids[:3]  # max 3

    compared_courses = [get_course_by_id(cid) for cid in course_ids]
    compared_courses = [c for c in compared_courses if c]

    return render_template("compare.html", courses=compared_courses)


# ===============================
# Routes – Dashboard & Profile
# ===============================

@app.route("/dashboard")
@login_required
def dashboard():
    user_interest = session.get("user_interest", "Machine Learning")
    user_domain = session.get("user_domain", "Beginner")

    recommended_courses, matched_keywords = recommend_courses(
        f"{user_interest} {user_domain}", top_n=3, return_keywords=True
    )
    also_like_courses = recommend_courses(f"{user_interest}", top_n=3)
    random.shuffle(also_like_courses)

    # Progress summary
    db = get_db()
    in_progress_count = db.execute(
        "SELECT COUNT(*) as c FROM progress WHERE user_id=? AND status='in_progress'",
        (session["user_id"],)
    ).fetchone()['c']
    completed_count = db.execute(
        "SELECT COUNT(*) as c FROM progress WHERE user_id=? AND status='completed'",
        (session["user_id"],)
    ).fetchone()['c']
    bookmark_count = db.execute(
        "SELECT COUNT(*) as c FROM bookmarks WHERE user_id=?",
        (session["user_id"],)
    ).fetchone()['c']

    return render_template(
        "dashboard.html",
        recommended_courses=recommended_courses,
        also_like_courses=also_like_courses,
        matched_keywords=matched_keywords,
        in_progress_count=in_progress_count,
        completed_count=completed_count,
        bookmark_count=bookmark_count
    )


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    db = get_db()
    user = db.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        interest = request.form.get("interest", "")
        domain = request.form.get("domain", "")
        new_password = request.form.get("new_password", "")

        updates = []
        values = []

        if name:
            updates.append("name=?")
            values.append(name)
            session["user_name"] = name
        if interest:
            updates.append("interest=?")
            values.append(interest)
            session["user_interest"] = interest
        if domain:
            updates.append("domain=?")
            values.append(domain)
            session["user_domain"] = domain
        if new_password:
            updates.append("password_hash=?")
            values.append(generate_password_hash(new_password))

        if updates:
            values.append(session["user_id"])
            db.execute(f"UPDATE users SET {', '.join(updates)} WHERE id=?", values)
            db.commit()
            flash("Profile updated successfully!", "success")
            return redirect(url_for("profile"))
        else:
            flash("No changes made.", "info")

    return render_template("profile.html", user=user)


# ===============================
# Routes – Bookmarks
# ===============================

@app.route("/bookmark/<int:course_id>", methods=["POST"])
@login_required
def toggle_bookmark(course_id):
    db = get_db()
    existing = db.execute(
        "SELECT id FROM bookmarks WHERE user_id=? AND course_id=?",
        (session["user_id"], course_id)
    ).fetchone()

    if existing:
        db.execute("DELETE FROM bookmarks WHERE user_id=? AND course_id=?",
                   (session["user_id"], course_id))
        db.commit()
        flash("Bookmark removed.", "info")
        is_bookmarked = False
    else:
        db.execute("INSERT INTO bookmarks (user_id, course_id) VALUES (?, ?)",
                   (session["user_id"], course_id))
        db.commit()
        flash("Course bookmarked! ❤️", "success")
        is_bookmarked = True

    # AJAX response
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"bookmarked": is_bookmarked})

    return redirect(request.referrer or url_for("courses_list"))


@app.route("/saved")
@login_required
def saved_courses():
    db = get_db()
    rows = db.execute(
        "SELECT course_id, bookmarked_at FROM bookmarks WHERE user_id=? ORDER BY bookmarked_at DESC",
        (session["user_id"],)
    ).fetchall()

    saved = []
    for r in rows:
        course = get_course_by_id(r["course_id"])
        if course:
            course["bookmarked_at"] = r["bookmarked_at"]
            saved.append(course)

    return render_template("saved.html", courses=saved)


# ===============================
# Routes – Progress Tracker
# ===============================

@app.route("/progress/set/<int:course_id>", methods=["POST"])
@login_required
def set_progress(course_id):
    status = request.form.get("status")
    if status not in ("in_progress", "completed"):
        flash("Invalid status.", "danger")
        return redirect(request.referrer or url_for("courses_list"))

    db = get_db()
    existing = db.execute(
        "SELECT id, status FROM progress WHERE user_id=? AND course_id=?",
        (session["user_id"], course_id)
    ).fetchone()

    if existing:
        completed_at = datetime.now() if status == "completed" else None
        db.execute(
            "UPDATE progress SET status=?, completed_at=? WHERE user_id=? AND course_id=?",
            (status, completed_at, session["user_id"], course_id)
        )
    else:
        completed_at = datetime.now() if status == "completed" else None
        db.execute(
            "INSERT INTO progress (user_id, course_id, status, completed_at) VALUES (?,?,?,?)",
            (session["user_id"], course_id, status, completed_at)
        )
    db.commit()

    label = "In Progress" if status == "in_progress" else "Completed ✅"
    flash(f"Course marked as {label}!", "success")
    return redirect(request.referrer or url_for("courses_list"))


@app.route("/progress/remove/<int:course_id>", methods=["POST"])
@login_required
def remove_progress(course_id):
    db = get_db()
    db.execute("DELETE FROM progress WHERE user_id=? AND course_id=?",
               (session["user_id"], course_id))
    db.commit()
    flash("Course removed from tracker.", "info")
    return redirect(url_for("my_progress"))


@app.route("/my-progress")
@login_required
def my_progress():
    db = get_db()
    rows = db.execute(
        "SELECT course_id, status, started_at, completed_at FROM progress WHERE user_id=? ORDER BY started_at DESC",
        (session["user_id"],)
    ).fetchall()

    in_progress = []
    completed = []
    for r in rows:
        course = get_course_by_id(r["course_id"])
        if course:
            course["started_at"] = r["started_at"]
            course["completed_at"] = r["completed_at"]
            if r["status"] == "in_progress":
                in_progress.append(course)
            else:
                completed.append(course)

    return render_template("progress.html", in_progress=in_progress, completed=completed)


# ===============================
# Routes – Reviews & Ratings
# ===============================

@app.route("/review/<int:course_id>", methods=["POST"])
@login_required
def submit_review(course_id):
    rating = request.form.get("rating")
    review_text = request.form.get("review_text", "").strip()

    try:
        rating = int(rating)
        if rating < 1 or rating > 5:
            raise ValueError
    except (ValueError, TypeError):
        flash("Please select a valid rating (1-5).", "danger")
        return redirect(url_for("course_detail", course_id=course_id))

    db = get_db()
    existing = db.execute(
        "SELECT id FROM reviews WHERE user_id=? AND course_id=?",
        (session["user_id"], course_id)
    ).fetchone()

    if existing:
        db.execute(
            "UPDATE reviews SET rating=?, review_text=?, created_at=? WHERE user_id=? AND course_id=?",
            (rating, review_text, datetime.now(), session["user_id"], course_id)
        )
        flash("Your review has been updated!", "success")
    else:
        db.execute(
            "INSERT INTO reviews (user_id, course_id, rating, review_text) VALUES (?,?,?,?)",
            (session["user_id"], course_id, rating, review_text)
        )
        flash("Review submitted! Thank you ⭐", "success")

    db.commit()
    return redirect(url_for("course_detail", course_id=course_id))


# ===============================
# Routes – Skill Gap Analyzer
# ===============================

@app.route("/skill-gap", methods=["GET", "POST"])
@login_required
def skill_gap():
    learning_path = []
    current_skills = ""
    target_role = ""

    if request.method == "POST":
        current_skills = request.form.get("current_skills", "").strip()
        target_role = request.form.get("target_role", "").strip()

        if not target_role:
            flash("Please enter a target role.", "warning")
            return render_template("skill_gap.html", learning_path=[], current_skills=current_skills, target_role=target_role)

        # Build skill gap query: search for target role courses, filter out current skills
        skill_query = f"{target_role} beginner intermediate"
        all_candidates = recommend_courses(skill_query, top_n=9)

        # Deprioritize courses that heavily overlap with current skills
        current_set = set(s.strip().lower() for s in current_skills.split(",") if s.strip())

        def gap_score(course):
            skills_str = str(course.get("skills", "")).lower()
            overlap = sum(1 for s in current_set if s in skills_str)
            return overlap

        # Sort: low overlap first (these are the gap courses)
        learning_path = sorted(all_candidates, key=gap_score)
        # Add step numbers
        for i, course in enumerate(learning_path):
            course["step"] = i + 1

        # Log search
        db = get_db()
        db.execute(
            "INSERT INTO search_logs (user_id, query, results_count) VALUES (?, ?, ?)",
            (session["user_id"], f"[SKILL-GAP] {current_skills} → {target_role}", len(learning_path))
        )
        db.commit()

    return render_template("skill_gap.html", learning_path=learning_path,
                           current_skills=current_skills, target_role=target_role)


# ===============================
# Routes – Admin Panel
# ===============================

@app.route("/admin")
@login_required
@admin_required
def admin_panel():
    db = get_db()

    total_users = db.execute("SELECT COUNT(*) as c FROM users").fetchone()['c']
    total_searches = db.execute("SELECT COUNT(*) as c FROM search_logs").fetchone()['c']
    total_bookmarks = db.execute("SELECT COUNT(*) as c FROM bookmarks").fetchone()['c']
    total_reviews = db.execute("SELECT COUNT(*) as c FROM reviews").fetchone()['c']

    # Top 10 searched queries
    top_queries = db.execute("""
        SELECT query, COUNT(*) as freq 
        FROM search_logs 
        WHERE query NOT LIKE '[SKILL-GAP]%'
        GROUP BY query ORDER BY freq DESC LIMIT 10
    """).fetchall()

    # Most bookmarked courses (by course_id count)
    most_bookmarked = db.execute("""
        SELECT course_id, COUNT(*) as cnt 
        FROM bookmarks GROUP BY course_id ORDER BY cnt DESC LIMIT 8
    """).fetchall()
    most_bookmarked_courses = []
    for row in most_bookmarked:
        c = get_course_by_id(row['course_id'])
        if c:
            c['bookmark_count'] = row['cnt']
            most_bookmarked_courses.append(c)

    # Recent registrations
    recent_users = db.execute("""
        SELECT name, email, interest, domain, created_at 
        FROM users ORDER BY created_at DESC LIMIT 10
    """).fetchall()

    # Top reviewed courses
    top_reviewed = db.execute("""
        SELECT course_id, AVG(rating) as avg_r, COUNT(*) as cnt
        FROM reviews GROUP BY course_id ORDER BY cnt DESC LIMIT 8
    """).fetchall()
    top_reviewed_courses = []
    for row in top_reviewed:
        c = get_course_by_id(row['course_id'])
        if c:
            c['avg_rating'] = round(row['avg_r'], 1)
            c['review_count'] = row['cnt']
            top_reviewed_courses.append(c)

    return render_template("admin.html",
                           total_users=total_users,
                           total_searches=total_searches,
                           total_bookmarks=total_bookmarks,
                           total_reviews=total_reviews,
                           top_queries=top_queries,
                           most_bookmarked_courses=most_bookmarked_courses,
                           recent_users=recent_users,
                           top_reviewed_courses=top_reviewed_courses)


# ===============================
# Routes – Learning Path Generator
# ===============================

@app.route("/learning-path", methods=["GET", "POST"])
@login_required
def learning_path():
    path_stages = []
    goal = ""

    if request.method == "POST":
        goal = request.form.get("goal", "").strip()
        if goal:
            levels     = ["Beginner", "Intermediate", "Advanced"]
            est_hours  = [10, 20, 30]
            icons      = ["\U0001f331", "\U0001f680", "\U0001f3c6"]
            colors     = ["success", "warning", "danger"]

            user_progress_map = get_user_progress_map(session["user_id"])
            user_bookmarks    = get_user_bookmarks(session["user_id"])

            for lv, hrs, icon, color in zip(levels, est_hours, icons, colors):
                # Use hard level filter: only courses of exactly this level
                courses = recommend_for_stage(
                    query=goal,
                    target_level=lv,
                    top_n=2
                )
                for c in courses:
                    c["progress_status"] = user_progress_map.get(c["id"])
                    c["is_bookmarked"]   = c["id"] in user_bookmarks
                path_stages.append({
                    "level":     lv,
                    "icon":      icon,
                    "est_hours": hrs,
                    "color":     color,
                    "courses":   courses
                })

            # Log to analytics
            db = get_db()
            db.execute(
                "INSERT INTO search_logs (user_id, query, results_count) VALUES (?,?,?)",
                (session["user_id"], f"[LEARNING-PATH] {goal}", 6)
            )
            db.commit()

    return render_template("learning_path.html", path_stages=path_stages, goal=goal)


# ===============================
# Routes – Knowledge Galaxy
# ===============================

@app.route("/galaxy")
@login_required
def galaxy():
    return render_template("galaxy.html")


@app.route("/api/graph")
@login_required
def api_graph():
    from sklearn.metrics.pairwise import cosine_similarity as cs

    # Sample up to 200 courses for smooth browser rendering
    SAMPLE_SIZE = min(200, len(courses_df))
    sample_df = courses_df.sample(SAMPLE_SIZE, random_state=42).copy().reset_index(drop=True)

    # User context
    user_bookmarks     = get_user_bookmarks(session["user_id"])
    user_progress_map  = get_user_progress_map(session["user_id"])

    # Compute which courses are recommended for this user
    interest_query  = f"{session.get('user_interest', '')} {session.get('user_domain', '')}".strip()
    recommended_ids = set()
    if interest_query:
        recs = recommend_courses(interest_query, top_n=15)
        recommended_ids = {int(c['id']) for c in recs}

    # Build TF-IDF matrix for the sampled subset
    text_series = (
        sample_df.get('description', '').fillna('').astype(str)
        + ' '
        + sample_df.get('content', '').fillna('').astype(str)
    )
    sample_matrix  = tfidf.transform(text_series.tolist())
    sim_matrix     = cs(sample_matrix)           # 200x200 dense matrix – fast

    # Build nodes
    nodes = []
    for i, row in sample_df.iterrows():
        cid    = int(row['id'])
        status = user_progress_map.get(cid)
        nodes.append({
            "id":           cid,
            "title":        str(row.get('title', 'Unknown'))[:55],
            "level":        str(row.get('level', 'Unknown')),
            "rating":       round(float(row.get('rating') or 4.5), 1),
            "provider":     str(row.get('source', row.get('provider', 'Online')))[:30],
            "skills":       str(row.get('skills', ''))[:80],
            "link":         str(row.get('link', '#')),
            "status":       status or 'none',
            "bookmarked":   cid in user_bookmarks,
            "recommended":  cid in recommended_ids,
        })

    # Build edges: top-3 most similar neighbours per node
    TOP_K     = 3
    THRESHOLD = 0.10
    seen_pairs = set()
    links = []

    for i in range(len(sample_df)):
        row_sims       = sim_matrix[i].copy()
        row_sims[i]    = 0.0            # exclude self-similarity
        top_neighbours = np.argsort(row_sims)[-TOP_K:][::-1]

        for j in top_neighbours:
            sim = float(row_sims[j])
            if sim < THRESHOLD:
                continue
            pair = (min(i, j), max(i, j))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            links.append({
                "source": int(sample_df.iloc[i]['id']),
                "target": int(sample_df.iloc[j]['id']),
                "value":  round(sim, 3),
            })

    # Log to analytics
    db = get_db()
    db.execute(
        "INSERT INTO search_logs (user_id, query, results_count) VALUES (?,?,?)",
        (session["user_id"], "[GALAXY-VIEW]", SAMPLE_SIZE)
    )
    db.commit()

    return jsonify({"nodes": nodes, "links": links})


if __name__ == "__main__":
    app.run(debug=True)
