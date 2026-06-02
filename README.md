# Reddit Sentiment Analysis

A standalone Python script that collects 100 Reddit posts (via the official
Reddit API using PRAW), runs sentiment analysis on each post with NLTK VADER,
saves the results to a CSV, and generates bar + pie chart visualizations.

## Features

- Collects exactly 100 posts (configurable with `--limit`) — **posts only, no comments**.
- Two collection modes: by **subreddit** or by **keyword search**.
- Uses the official Reddit API through **PRAW** (no aggressive HTML scraping).
- Credentials are kept out of the code via **environment variables**.
- Sentiment scoring with **NLTK VADER** (ideal for short social-media text).
- Polite rate-limit handling so Reddit is not hammered.
- Outputs a CSV plus a bar chart and a pie chart.

## Compliance: structure, robots.txt & rate limits

This scraper is tuned to Reddit's structure and respects its access rules:

- **Official API, not HTML scraping.** All data comes through Reddit's
  authenticated OAuth API (`oauth.reddit.com`) via PRAW, using Reddit's native
  listing types (`hot`, `new`, `top`, `rising`, `search`) and submission model.
- **robots.txt.** `https://www.reddit.com/robots.txt` governs crawlers that
  fetch the HTML website — it does **not** apply to the authenticated API,
  which is instead governed by Reddit's Data API Terms. This script makes
  **zero** requests to robots.txt-restricted HTML endpoints, which is the
  compliant alternative to page scraping.
- **Rate limiting.** PRAW automatically honors Reddit's `X-Ratelimit-*`
  headers, a descriptive `REDDIT_USER_AGENT` is required for identification,
  and an extra courtesy delay is added between posts.

## 1. Install dependencies

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

pip install -r requirements.txt
```

The VADER lexicon downloads automatically on the first run.

## 2. Create a Reddit API app

1. Go to <https://www.reddit.com/prefs/apps>.
2. Click **create another app...**.
3. Choose type **script**.
4. Set redirect uri to `http://localhost:8080`.
5. Click **create app**.
6. Copy the **client id** (under the app name) and the **secret**.

## 3. Add your credentials

Copy `.env.example` to `.env` and fill in your values:

```
REDDIT_CLIENT_ID=your_client_id_here
REDDIT_CLIENT_SECRET=your_client_secret_here
REDDIT_USER_AGENT=sentiment-script by u/your_reddit_username
```

## 4. Run

```bash
python reddit_sentiment_analysis.py --subreddit technology
python reddit_sentiment_analysis.py --keyword "Michael Jackson biopic"
```

Optional flags: `--limit 100`, `--sort hot`, `--time-filter week`.

## Output

| File | Description |
| --- | --- |
| `reddit_sentiment_results.csv` | One row per post with all fields + sentiment |
| `sentiment_bar_chart.jpg` | Bar chart of sentiment distribution |
| `sentiment_pie_chart.jpg` | Pie chart of sentiment distribution |

### CSV columns

`post_id`, `title`, `body`, `subreddit`, `author`, `score`, `created_date`,
`url`, `sentiment_score`, `sentiment_label`

### Sentiment rules

- compound score >= 0.05 → **positive**
- compound score <= -0.05 → **negative**
- otherwise → **neutral**
