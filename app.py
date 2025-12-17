import os
import re
import sqlite3
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer

import plotly.express as px
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt

from googleapiclient.discovery import build

# --------------------------
# Setup
# --------------------------
nltk.download('vader_lexicon')
nltk.download('stopwords')
nltk.download('wordnet')

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Ensure static dirs exist
os.makedirs('static/images', exist_ok=True)
os.makedirs('static/charts', exist_ok=True)

# NLTK tools
wnl = WordNetLemmatizer()
sia = SentimentIntensityAnalyzer()
stop_words = stopwords.words('english')

# YouTube Data API key (set environment variable YT_API_KEY for safety)
API_KEY = "AIzaSyAeCWeH7t5ndqdnKm1inEXUhv45wTd3L_Q"
# --------------------------
# DB (SQLite) for caching
# --------------------------
def init_db():
    conn = sqlite3.connect("comments.db")
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS comments (
                 url TEXT,
                 comment TEXT,
                 ts TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

def cache_comments(url, comments):
    conn = sqlite3.connect("comments.db")
    c = conn.cursor()
    ts = datetime.now(datetime.UTC).isoformat()
    rows = [(url, comment, ts) for comment in comments]
    c.executemany("INSERT INTO comments (url, comment, ts) VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()

def get_cached_comments(url):
    conn = sqlite3.connect("comments.db")
    c = conn.cursor()
    c.execute("SELECT comment FROM comments WHERE url=?", (url,))
    results = [row[0] for row in c.fetchall()]
    conn.close()
    return results

def clear_cache_for_url(url):
    conn = sqlite3.connect("comments.db")
    c = conn.cursor()
    c.execute("DELETE FROM comments WHERE url=?", (url,))
    conn.commit()
    conn.close()


# --------------------------
# YouTube Data API
# --------------------------
def extract_video_id(url):
    """
    Handles typical YouTube URL forms:
    - https://www.youtube.com/watch?v=VIDEO_ID
    - https://youtu.be/VIDEO_ID
    - With extra params like &t=50s
    """
    if "youtu.be/" in url:
        vid = url.split("youtu.be/")[-1]
        vid = vid.split("?")[0]
        return vid
    if "watch?v=" in url:
        vid = url.split("watch?v=")[-1]
        vid = vid.split("&")[0]
        return vid
    # Fallback: try regex for v param
    m = re.search(r"[?&]v=([^&]+)", url)
    return m.group(1) if m else url

def get_comments_api(video_id, max_pages=3, page_size=100):
    youtube = build("youtube", "v3", developerKey=API_KEY)
    comments = []
    next_page_token = None

    for _ in range(max_pages):
        req = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=page_size,
            textFormat="plainText",
            pageToken=next_page_token
        )
        resp = req.execute()

        for item in resp.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comment = snippet["textDisplay"]
            # filter out very short/very long like your original logic
            if 5 < len(comment) <= 500:
                comments.append(comment)

        next_page_token = resp.get("nextPageToken")
        if not next_page_token:
            break

    return comments


# --------------------------
# Cleaning and sentiment
# --------------------------
def clean(org_comments):
    out = []
    for x in org_comments:
        tokens = x.split()
        tokens = [i.lower().strip() for i in tokens]
        tokens = [i for i in tokens if i not in stop_words]
        tokens = [i for i in tokens if len(i) > 2]
        tokens = [wnl.lemmatize(i) for i in tokens]
        out.append(' '.join(tokens))
    return out

def returnsentiment(text):
    score = sia.polarity_scores(text)['compound']
    if score >= 0.05:
        sent = 'Positive'
    elif score <= -0.05:
        sent = 'Negative'
    else:
        sent = 'Neutral'
    return score, sent


# --------------------------
# Visualization
# --------------------------
def create_wordcloud(clean_reviews, out_path='static/images/woc.png'):
    # Clear previous images
    for f in os.listdir('static/images'):
        try:
            os.remove(os.path.join('static/images', f))
        except:
            pass

    for_wc = ' '.join(clean_reviews) if clean_reviews else "no comments"
    wcstops = set(STOPWORDS)
    wc = WordCloud(width=1400, height=800, stopwords=wcstops, background_color='white').generate(for_wc)
    plt.figure(figsize=(18, 10))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def plot_sentiment_distribution(np_count, nn_count, nne_count, out_path='static/charts/sentiment.html'):
    # Clear previous charts
    for f in os.listdir('static/charts'):
        try:
            os.remove(os.path.join('static/charts', f))
        except:
            pass

    data = {
        "Sentiment": ["Positive", "Negative", "Neutral"],
        "Count": [np_count, nn_count, nne_count]
    }
    fig = px.bar(
        data, x="Sentiment", y="Count", color="Sentiment",
        title="Sentiment Distribution of YouTube Comments",
        text="Count"
    )
    fig.update_traces(textposition='outside')
    fig.update_layout(yaxis=dict(title="Count"), xaxis=dict(title="Sentiment"))
    fig.write_html(out_path)


# --------------------------
# Routes
# --------------------------
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/results', methods=['GET'])
def results():
    url = request.args.get('url', '').strip()
    if not url:
        return redirect(url_for('home'))

    video_id = extract_video_id(url)

    # Try cache first
    org_comments = get_cached_comments(url)

    if not org_comments:
        # Fetch via API
        org_comments = get_comments_api(video_id)
        # Cache for future requests
        if org_comments:
            cache_comments(url, org_comments)

    clean_comments = clean(org_comments)

    # Sentiment scoring
    np_count, nn_count, nne_count = 0, 0, 0
    predictions, scores = [], []
    dic = []

    for i, cc in enumerate(clean_comments):
        score, sent = returnsentiment(cc)
        scores.append(score)
        predictions.append(sent.upper())
        if sent == 'Positive':
            np_count += 1
        elif sent == 'Negative':
            nn_count += 1
        else:
            nne_count += 1

        dic.append({
            'sent': predictions[-1],
            'clean_comment': cc,
            'org_comment': org_comments[i],
            'score': scores[-1]
        })

    # Visuals
    create_wordcloud(clean_comments, out_path='static/images/woc.png')
    plot_sentiment_distribution(np_count, nn_count, nne_count, out_path='static/charts/sentiment.html')

    return render_template(
        'result.html',
        n=len(clean_comments),
        nn=nn_count,
        np=np_count,
        nne=nne_count,
        dic=dic
    )

@app.route('/wc')
def wc():
    return render_template('wc.html')

if __name__ == '__main__':
    # For local development; in production use a WSGI server.
    app.run(debug=True)
