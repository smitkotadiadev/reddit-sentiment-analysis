#!/usr/bin/env python3
"""
=============================================================================
 Reddit Sentiment Analysis
=============================================================================

WHAT THIS SCRIPT DOES
---------------------------------------------------------------------------
1. Collects exactly 100 Reddit posts (posts only, no comments) from either:
       - a subreddit, or
       - a keyword search
2. Runs sentiment analysis on each post using NLTK VADER (great for short,
   informal, social-media style text).
3. Saves all collected data + sentiment to `reddit_sentiment_results.csv`.
4. Generates two charts with matplotlib:
       - sentiment_bar_chart.jpg
       - sentiment_pie_chart.jpg

-----------------------------------------------------------------------------
COMPLIANCE: REDDIT STRUCTURE, robots.txt & RATE LIMITS
-----------------------------------------------------------------------------
This tool is tuned to Reddit's structure and respects its access rules:

* OFFICIAL API, NOT HTML SCRAPING.
  Data is collected through Reddit's authenticated OAuth API
  (oauth.reddit.com) using PRAW. We never crawl or parse the public HTML
  website pages.

* WHY robots.txt IS HANDLED THE RIGHT WAY.
  https://www.reddit.com/robots.txt is a directive for web *crawlers* that
  fetch the HTML site. It does NOT govern the authenticated API. API usage
  is instead governed by Reddit's Data API Terms and its rate-limit headers.
  By going through the API, we stay within the channel Reddit explicitly
  provides for programmatic access -- the compliant alternative to scraping
  pages that robots.txt would restrict. As a result this script issues ZERO
  requests to robots.txt-restricted HTML endpoints.

* RATE LIMITING (so Reddit is never hammered).
  - PRAW automatically reads Reddit's X-Ratelimit-* response headers and
    sleeps as needed to stay within Reddit's allowance.
  - A descriptive REDDIT_USER_AGENT is required (Reddit's API rules mandate
    identifying your client) -- see setup below.
  - An extra courtesy delay (POLITE_DELAY_SECONDS) is added between posts.

-----------------------------------------------------------------------------
SETUP INSTRUCTIONS
-----------------------------------------------------------------------------

1) INSTALL DEPENDENCIES
   It is recommended to use a virtual environment:

       python -m venv venv
       # Windows:
       venv\\Scripts\\activate
       # macOS / Linux:
       source venv/bin/activate

   Then install the required packages:

       pip install -r requirements.txt

   (Or manually: pip install praw nltk matplotlib pandas python-dotenv)

   The first run will automatically download the small VADER lexicon used
   by NLTK, so no extra manual step is required.

2) CREATE A REDDIT API APP (to get your credentials)
   a. Log in to Reddit and go to:  https://www.reddit.com/prefs/apps
   b. Click "create another app..." (or "are you a developer? create an app").
   c. Fill out the form:
        - name:         anything you like (e.g. "sentiment-script")
        - type:         choose "script"
        - description:  optional
        - about url:    optional (can be left blank)
        - redirect uri: http://localhost:8080   (required, but unused here)
   d. Click "create app".
   e. You will now see:
        - The CLIENT ID:     the short string just under the app name
                             (under the text "personal use script").
        - The CLIENT SECRET: the value labeled "secret".

3) WHERE TO PLACE API CREDENTIALS
   This script reads credentials from environment variables so they are never
   hardcoded. You can provide them in EITHER of these ways:

   Option A - Use a `.env` file (easiest):
       Create a file named `.env` in the same folder as this script with:

           REDDIT_CLIENT_ID=your_client_id_here
           REDDIT_CLIENT_SECRET=your_client_secret_here
           REDDIT_USER_AGENT=sentiment-script by u/your_reddit_username

       (A template is provided in `.env.example`.)

   Option B - Export real environment variables in your shell:
       # Windows (PowerShell):
       $env:REDDIT_CLIENT_ID="your_client_id_here"
       $env:REDDIT_CLIENT_SECRET="your_client_secret_here"
       $env:REDDIT_USER_AGENT="sentiment-script by u/your_reddit_username"

       # macOS / Linux:
       export REDDIT_CLIENT_ID="your_client_id_here"
       export REDDIT_CLIENT_SECRET="your_client_secret_here"
       export REDDIT_USER_AGENT="sentiment-script by u/your_reddit_username"

4) HOW TO RUN THE SCRIPT
   Collect from a subreddit:
       python reddit_sentiment_analysis.py --subreddit technology

   Collect by keyword search:
       python reddit_sentiment_analysis.py --keyword "artificial intelligence"

   Optional flags:
       --limit 100            How many posts to collect (default: 100)
       --sort hot             Sort order: hot, new, top, rising, relevance
       --time-filter week     For 'top'/'relevance': hour, day, week, month, year, all

=============================================================================
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone

# --- Third-party imports (wrapped so we can give a friendly message) --------
try:
    import praw
    from prawcore.exceptions import PrawcoreException
    import matplotlib

    # Use a non-interactive backend so charts can be saved on headless servers.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
except ImportError as exc:
    sys.exit(
        f"Missing dependency: {exc.name}\n"
        "Please install the requirements first:\n"
        "    pip install -r requirements.txt"
    )

# python-dotenv is optional; if present we auto-load a local .env file.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    # Not installed: that's fine, we'll just read real environment variables.
    pass


# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------
DEFAULT_POST_LIMIT = 100
OUTPUT_CSV = "reddit_sentiment_results.csv"
BAR_CHART_FILE = "sentiment_bar_chart.jpg"
PIE_CHART_FILE = "sentiment_pie_chart.jpg"

# VADER compound-score thresholds (per the project requirements).
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05

# Polite delay (seconds) between fetching posts so we don't hammer the API.
# PRAW already handles Reddit's rate limits, but this adds a courteous pause.
POLITE_DELAY_SECONDS = 0.1

# Consistent colors for the three sentiment categories across both charts.
SENTIMENT_COLORS = {
    "positive": "#4CAF50",  # green
    "neutral": "#9E9E9E",   # gray
    "negative": "#F44336",  # red
}
SENTIMENT_ORDER = ["positive", "neutral", "negative"]


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_arguments():
    """Define and parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Collect 100 Reddit posts and analyze their sentiment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python reddit_sentiment_analysis.py --subreddit technology\n"
            '  python reddit_sentiment_analysis.py --keyword "artificial intelligence"'
        ),
    )

    # The user must choose exactly ONE source: a subreddit OR a keyword.
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument(
        "--subreddit",
        help="Name of the subreddit to collect posts from (e.g. technology).",
    )
    source_group.add_argument(
        "--keyword",
        help='Keyword/phrase to search Reddit for (e.g. "artificial intelligence").',
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_POST_LIMIT,
        help=f"Number of posts to collect (default: {DEFAULT_POST_LIMIT}).",
    )
    parser.add_argument(
        "--sort",
        default=None,
        choices=["hot", "new", "top", "rising", "relevance"],
        help="Sort order for the posts. Defaults to 'hot' for subreddits "
        "and 'relevance' for keyword searches.",
    )
    parser.add_argument(
        "--time-filter",
        default="all",
        choices=["hour", "day", "week", "month", "year", "all"],
        help="Time window for 'top'/'relevance' sorts (default: all).",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Credentials & client setup
# ---------------------------------------------------------------------------
def get_reddit_client():
    """
    Build and return an authenticated (read-only) PRAW Reddit client.

    Credentials are read from environment variables and never hardcoded.
    Raises SystemExit with a clear message if any credential is missing.
    """
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT")

    # Basic error handling for missing credentials.
    missing = [
        name
        for name, value in (
            ("REDDIT_CLIENT_ID", client_id),
            ("REDDIT_CLIENT_SECRET", client_secret),
            ("REDDIT_USER_AGENT", user_agent),
        )
        if not value
    ]
    if missing:
        sys.exit(
            "ERROR: Missing required environment variable(s): "
            + ", ".join(missing)
            + "\n\nPlease set them in a .env file or your shell. "
            "See the setup instructions at the top of this script."
        )

    try:
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        # Read-only mode is all we need to collect public posts.
        reddit.read_only = True
    except Exception as exc:  # noqa: BLE001 - surface any setup error clearly
        sys.exit(f"ERROR: Could not initialize the Reddit client: {exc}")

    return reddit


# ---------------------------------------------------------------------------
# Post collection
# ---------------------------------------------------------------------------
def collect_posts(reddit, args):
    """
    Collect posts from Reddit based on the chosen source (subreddit or keyword).

    Returns a list of dictionaries, one per post (sentiment added later).
    """
    posts = []

    # Decide which iterator (listing generator) to use.
    if args.subreddit:
        sort = args.sort or "hot"
        print(f"Collecting up to {args.limit} posts from r/{args.subreddit} (sort={sort})...")
        subreddit = reddit.subreddit(args.subreddit)

        if sort == "hot":
            listing = subreddit.hot(limit=args.limit)
        elif sort == "new":
            listing = subreddit.new(limit=args.limit)
        elif sort == "rising":
            listing = subreddit.rising(limit=args.limit)
        elif sort == "top":
            listing = subreddit.top(time_filter=args.time_filter, limit=args.limit)
        else:
            # 'relevance' is not valid for browsing a subreddit; fall back to hot.
            listing = subreddit.hot(limit=args.limit)
    else:
        sort = args.sort or "relevance"
        print(f'Searching Reddit for "{args.keyword}" (sort={sort})...')
        # search() lives on a subreddit; "all" searches across all of Reddit.
        listing = reddit.subreddit("all").search(
            args.keyword,
            sort=sort,
            time_filter=args.time_filter,
            limit=args.limit,
        )

    # Iterate the listing with polite pauses and per-post error handling.
    try:
        for submission in listing:
            try:
                posts.append(extract_post_data(submission))
            except Exception as exc:  # noqa: BLE001 - skip a bad post, keep going
                print(f"  Warning: skipped a post due to an error: {exc}")
                continue

            # Polite delay so we don't hammer Reddit.
            time.sleep(POLITE_DELAY_SECONDS)
    except PrawcoreException as exc:
        # Network / auth / rate-limit type errors from Reddit's API.
        if not posts:
            sys.exit(f"ERROR: Reddit API request failed: {exc}")
        print(f"  Warning: stopped early due to a Reddit API error: {exc}")

    return posts


def extract_post_data(submission):
    """Pull the fields we care about out of a single PRAW submission object."""
    # author can be None if the account was deleted/suspended.
    author = str(submission.author) if submission.author else "[deleted]"

    created = datetime.fromtimestamp(
        submission.created_utc, tz=timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    return {
        "post_id": submission.id,
        "title": submission.title or "",
        "body": submission.selftext or "",
        "subreddit": str(submission.subreddit),
        "author": author,
        "score": submission.score,
        "created_date": created,
        "url": f"https://www.reddit.com{submission.permalink}",
    }


# ---------------------------------------------------------------------------
# Sentiment analysis
# ---------------------------------------------------------------------------
def build_sentiment_analyzer():
    """
    Create a VADER analyzer, downloading the lexicon on first run if needed.
    """
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        # The VADER lexicon hasn't been downloaded yet; fetch it quietly.
        print("Downloading VADER lexicon (one-time setup)...")
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()


def classify_sentiment(compound):
    """Convert a VADER compound score into a label using the required rules."""
    if compound >= POSITIVE_THRESHOLD:
        return "positive"
    if compound <= NEGATIVE_THRESHOLD:
        return "negative"
    return "neutral"


def add_sentiment(posts, analyzer):
    """
    Analyze sentiment for each post and attach score + label.

    The title and body are combined so the analysis reflects the full post.
    """
    print("Running sentiment analysis...")
    for post in posts:
        text = f"{post['title']} {post['body']}".strip()
        scores = analyzer.polarity_scores(text)
        compound = scores["compound"]
        post["sentiment_score"] = round(compound, 4)
        post["sentiment_label"] = classify_sentiment(compound)
    return posts


# ---------------------------------------------------------------------------
# Output: CSV
# ---------------------------------------------------------------------------
def save_to_csv(posts, filename=OUTPUT_CSV):
    """Write all collected posts (with sentiment) to a CSV file."""
    fieldnames = [
        "post_id",
        "title",
        "body",
        "subreddit",
        "author",
        "score",
        "created_date",
        "url",
        "sentiment_score",
        "sentiment_label",
    ]

    try:
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(posts)
    except OSError as exc:
        sys.exit(f"ERROR: Could not write CSV file '{filename}': {exc}")

    print(f"Saved {len(posts)} posts to {filename}")


# ---------------------------------------------------------------------------
# Output: Charts
# ---------------------------------------------------------------------------
def count_sentiments(posts):
    """Return a dict of sentiment_label -> count, in a fixed order."""
    counts = {label: 0 for label in SENTIMENT_ORDER}
    for post in posts:
        counts[post["sentiment_label"]] += 1
    return counts


def make_bar_chart(counts, filename=BAR_CHART_FILE):
    """Create and save a bar chart of the sentiment distribution."""
    labels = SENTIMENT_ORDER
    values = [counts[label] for label in labels]
    colors = [SENTIMENT_COLORS[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, values, color=colors)

    ax.set_title("Reddit Post Sentiment Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Number of Posts")

    # Label each bar with its count for readability.
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            str(value),
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    fig.savefig(filename, dpi=150, format="jpg")
    plt.close(fig)
    print(f"Saved bar chart to {filename}")


def make_pie_chart(counts, filename=PIE_CHART_FILE):
    """Create and save a pie chart of the sentiment distribution."""
    # Only include categories that actually have posts (avoids empty slices).
    labels = [label for label in SENTIMENT_ORDER if counts[label] > 0]
    values = [counts[label] for label in labels]
    colors = [SENTIMENT_COLORS[label] for label in labels]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        textprops={"fontweight": "bold"},
    )
    ax.set_title("Reddit Post Sentiment Distribution", fontsize=14, fontweight="bold")
    ax.axis("equal")  # keep the pie circular

    fig.tight_layout()
    fig.savefig(filename, dpi=150, format="jpg")
    plt.close(fig)
    print(f"Saved pie chart to {filename}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_arguments()

    # Error handling for a missing keyword/subreddit.
    # We support an env var fallback so the source can be configured later
    # without editing the script (e.g. REDDIT_SUBREDDIT / REDDIT_KEYWORD).
    if not args.subreddit and not args.keyword:
        args.subreddit = os.getenv("REDDIT_SUBREDDIT")
        args.keyword = os.getenv("REDDIT_KEYWORD")

    if not args.subreddit and not args.keyword:
        sys.exit(
            "ERROR: You must provide a source to collect from.\n"
            "Use one of:\n"
            "    --subreddit <name>        e.g. --subreddit technology\n"
            '    --keyword "<phrase>"      e.g. --keyword "artificial intelligence"\n'
            "Or set the REDDIT_SUBREDDIT or REDDIT_KEYWORD environment variable."
        )

    if args.limit <= 0:
        sys.exit("ERROR: --limit must be a positive number.")

    # 1. Connect to Reddit.
    reddit = get_reddit_client()

    # 2. Collect posts.
    posts = collect_posts(reddit, args)
    if not posts:
        sys.exit(
            "ERROR: No posts were collected. Double-check the subreddit name "
            "or keyword and try again."
        )
    print(f"Collected {len(posts)} posts.")

    # 3. Sentiment analysis.
    analyzer = build_sentiment_analyzer()
    posts = add_sentiment(posts, analyzer)

    # 4. Save CSV.
    save_to_csv(posts)

    # 5. Build charts.
    counts = count_sentiments(posts)
    make_bar_chart(counts)
    make_pie_chart(counts)

    # 6. Quick summary to the console.
    print("\nSentiment summary:")
    for label in SENTIMENT_ORDER:
        print(f"  {label.capitalize():<9}: {counts[label]}")
    print("\nDone!")


if __name__ == "__main__":
    main()
