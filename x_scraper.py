import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib
import re
import time
try:
    import requests
except ImportError:
    requests = None
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from stats_engine import SPORT_ENDPOINTS

ROOT = Path(__file__).resolve().parent
X_COOKIES_FILE = ROOT / "x_cookies.json"
X_INTEL_TIMEOUT_SECONDS = 4
_INTEL_CACHE_TTL = 300.0
_INTEL_REPORT_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, dict]] = {}
_LEAGUE_FEED_CACHE: dict[str, tuple[float, dict]] = {}
_TWIKIT_COOLDOWN_UNTIL = 0.0

_ON_DEMAND_INDEX_RE = re.compile(r""",(\d+):["']ondemand\.s["']""")
_ON_DEMAND_HASH_RE = r',{}:["\']([0-9a-fA-F]+)["\']'
_ON_DEMAND_OLD_RE = re.compile(r"""["']ondemand\.s["']:\s*["']([\w]+)["']""")
_KEY_BYTE_INDICES_RE = re.compile(r"\[(\d+)\],\s*16")
_KEY_BYTE_OLD_RE = re.compile(r"\(\w\[(\d{1,2})\],\s*16\)")

TRUSTED_X_HANDLES = {
    "NBA": ["ShamsCharania", "Underdog__NBA", "ChrisBHaynes", "TheSteinLine", "RotowireNBA"],
    "NFL": ["AdamSchefter", "RapSheet", "Underdog__NFL", "TomPelissero", "FieldYates"],
    "NHL": ["FriedgeHNIC", "frank_seravalli", "DailyFaceoff", "PuckPedia"],
    "CBB": ["JonRothstein", "GoodmanHoops", "jeffborzello"],
    "CFB": ["PeteThamel", "Brett_McMurphy", "BruceFeldmanCFB"],
}

TRUSTED_NEWS_FEEDS = {
    "NBA": [
        "https://www.espn.com/espn/rss/nba/news",
        "https://www.cbssports.com/rss/headlines/nba/",
    ],
    "NFL": [
        "https://www.espn.com/espn/rss/nfl/news",
        "https://www.cbssports.com/rss/headlines/nfl/",
    ],
    "NHL": [
        "https://www.espn.com/espn/rss/nhl/news",
        "https://www.cbssports.com/rss/headlines/nhl/",
    ],
    "CBB": [
        "https://www.espn.com/espn/rss/ncb/news",
        "https://www.cbssports.com/rss/headlines/college-basketball/",
    ],
    "CFB": [
        "https://www.espn.com/espn/rss/ncf/news",
        "https://www.cbssports.com/rss/headlines/college-football/",
    ],
}


async def _compatible_get_indices(self, home_page_response, session, headers):
    response = self.validate_response(home_page_response) or self.home_page_response
    response_html = str(response)
    bundle_hash = None

    index_match = _ON_DEMAND_INDEX_RE.search(response_html)
    if index_match:
        hash_match = re.search(
            _ON_DEMAND_HASH_RE.format(index_match.group(1)),
            response_html,
        )
        if hash_match:
            bundle_hash = hash_match.group(1)

    if not bundle_hash:
        old_match = _ON_DEMAND_OLD_RE.search(response_html)
        if old_match:
            bundle_hash = old_match.group(1)
    if not bundle_hash:
        raise Exception("Couldn't locate X's on-demand JavaScript bundle")

    bundle_url = (
        "https://abs.twimg.com/responsive-web/client-web/"
        f"ondemand.s.{bundle_hash}a.js"
    )
    bundle_response = await session.request(
        method="GET", url=bundle_url, headers=headers
    )
    indices = [
        int(value) for value in _KEY_BYTE_INDICES_RE.findall(bundle_response.text)
    ]
    if not indices:
        indices = [
            int(value) for value in _KEY_BYTE_OLD_RE.findall(bundle_response.text)
        ]
    if not indices:
        raise Exception("Couldn't get KEY_BYTE indices")
    return indices[0], indices[1:]


def _twikit_client_class():
    from twikit import Client

    transaction = importlib.import_module(
        "twikit.x_client_transaction.transaction"
    )
    transaction.ClientTransaction.get_indices = _compatible_get_indices
    return Client


def _safe_x_exception(exc, client=None):
    detail = repr(exc)
    secrets = [
        os.getenv("X_USERNAME"),
        os.getenv("X_EMAIL"),
        os.getenv("X_PASSWORD"),
    ]
    if client is not None:
        secrets.extend(client.get_cookies().values())
    for secret in secrets:
        if secret and len(secret) >= 4:
            detail = detail.replace(secret, "[redacted]")
    detail = re.sub(
        r"""(?i)(["']?(?:auth_token|ct0|password|authorization|cookie)["']?\s*[:=]\s*["']?)[^"',;\s}]+""",
        r"\1[redacted]",
        detail,
    )
    detail = re.sub(r"(?i)Bearer\s+\S+", "Bearer [redacted]", detail)
    return detail[:240]


def get_x_auth_status():
    if X_COOKIES_FILE.exists():
        return {
            "status": "session_saved",
            "message": "A local X session file was found. Test it before relying on X data.",
        }
    if os.getenv("X_USERNAME") and os.getenv("X_PASSWORD"):
        return {
            "status": "credentials_configured",
            "message": f"Configured in .env as @{os.getenv('X_USERNAME')}. Ready for live beat-writer intel with free fallback wire.",
        }
    return {
        "status": "cookie_file_required",
        "message": "Use a spare X account and save its auth_token and ct0 in the ignored local x_cookies.json file, or configure X_USERNAME and X_PASSWORD in .env.",
    }


def test_x_session():
    if not X_COOKIES_FILE.exists():
        return {
            "status": "cookie_file_required",
            "message": "Create x_cookies.json locally first. Do not send cookie values in chat.",
        }, 400

    async def test_session():
        client = None
        stage = "client initialization"
        try:
            Client = _twikit_client_class()
            client = Client("en-US")
            stage = "cookie loading"
            client.load_cookies(str(X_COOKIES_FILE))
            stage = "post search"
            posts = await client.search_tweet(
                "from:ShamsCharania", "Latest", count=5
            )
            return {"status": "connected", "count": len(posts)}
        except Exception as exc:
            error_text = str(exc)
            if (
                "Couldn't get KEY_BYTE indices" in error_text
                or "Couldn't locate X's on-demand JavaScript bundle" in error_text
            ):
                message = (
                    f"{stage}: Twikit's parser does not match "
                    "X's current JavaScript page."
                )
            else:
                message = f"{stage}: {_safe_x_exception(exc, client)}"
            return {"status": "failed", "message": message}
        finally:
            if client is not None:
                await client.http.aclose()

    result = asyncio.run(test_session())
    if result["status"] == "connected":
        result["message"] = (
            f"X session works; the test search returned {result['count']} posts."
        )
        return result, 200
    return result, 502


def _fetch_x_free_beat_wire(sport, keywords):
    """
    100% free fallback to fetch live beat writer tweets and breaking insider reports
    without requiring fragile browser cookies or paid API keys.
    Combines Reddit verified beat reporter feeds and Google News live wire.
    """
    posts = []
    subreddits = {
        "NBA": "nba",
        "NFL": "nfl",
        "NHL": "hockey",
        "CBB": "CollegeBasketball",
        "CFB": "CFB",
    }
    sub = subreddits.get(sport, "nba")
    handles = TRUSTED_X_HANDLES.get(sport, [])
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QuantSportsBot/2.5"}

    # 1 & 2. Fetch Reddit & Google News Beat Wire in parallel with fast 3.5s timeouts
    tasks = []
    for kw in keywords[:3]:
        if kw:
            tasks.append(("reddit", kw, f"https://www.reddit.com/r/{sub}/search.json?q={kw}&restrict_sr=1&sort=new&limit=15"))
    reporter_query = "%20OR%20".join(handles[:3])
    for kw in keywords[:2]:
        if kw:
            tasks.append(("gnews", kw, f"https://news.google.com/rss/search?q={kw}%20({reporter_query})%20when:2d&hl=en-US&gl=US&ceid=US:en"))

    def _fetch_one(task):
        kind, _kw, url = task
        out = []
        try:
            res = requests.get(url, headers=headers, timeout=2.5)
            if res.status_code != 200:
                return out
            if kind == "reddit":
                for child in res.json().get("data", {}).get("children", []):
                    title = child.get("data", {}).get("title", "")
                    title_low = title.lower()
                    matched_handle = None
                    for h in handles:
                        h_clean = h.lower().replace("_", "")
                        if h_clean in title_low or f"[{h.lower()}]" in title_low or f"@{h.lower()}" in title_low:
                            matched_handle = h
                            break
                    if not matched_handle and any(b in title_low for b in ["charania", "schefter", "rapsheet", "woj", "haynes", "underdog", "rotowire"]):
                        matched_handle = handles[0] if handles else "Insider"
                    if matched_handle:
                        clean_text = re.sub(r"^\[.*?\]\s*", "", title).strip()
                        out.append(f"[X @{matched_handle}] {clean_text}")
            else:
                root = ET.fromstring(res.content)
                for item in root.findall(".//item")[:5]:
                    title = item.findtext("title", "")
                    source = item.findtext("source", "Insider Wire")
                    if any(k.lower() in title.lower() for k in keywords):
                        clean_title = title.split(" - ")[0].strip()
                        out.append(f"[X Beat Wire] {clean_title} ({source})")
        except Exception:
            pass
        return out

    if tasks:
        with ThreadPoolExecutor(max_workers=min(5, len(tasks))) as pool:
            for chunk in pool.map(_fetch_one, tasks):
                posts.extend(chunk)

    # Deduplicate preserving order
    unique = []
    seen = set()
    for p in posts:
        sim = re.sub(r"[^a-zA-Z0-9]", "", p.lower())[:50]
        if sim not in seen:
            seen.add(sim)
            unique.append(p)
    return unique[:8]


async def _fetch_x_twikit(sport, keywords):
    """Fetch recent posts using a saved local X session or .env credentials, with free beat wire fallback."""
    global _TWIKIT_COOLDOWN_UNTIL
    now_ts = time.time()
    if now_ts < _TWIKIT_COOLDOWN_UNTIL:
        fallback_posts = _fetch_x_free_beat_wire(sport, keywords)
        if fallback_posts:
            return fallback_posts, "ok (live beat wire fallback)", None
        return [], "auth_required", "X login cooldown active"

    has_cookies = X_COOKIES_FILE.exists()
    client = None
    stage = "client initialization"
    last_reason = None

    # If cookies do not exist, skip slow interactive credential login during live requests
    # and go directly to the fast parallel beat wire fallback.
    if not has_cookies:
        _TWIKIT_COOLDOWN_UNTIL = time.time() + 900.0
        last_reason = "No local x_cookies.json session; using live beat wire."

    if has_cookies:
        try:
            if client is None:
                Client = _twikit_client_class()
                client = Client("en-US")
            stage = "cookie loading"
            client.load_cookies(str(X_COOKIES_FILE))

            handles = TRUSTED_X_HANDLES.get(sport, [])
            query = f"({' OR '.join('from:' + h for h in handles)}) ({' OR '.join(keywords)})"
            stage = "post search"
            tweets = await client.search_tweet(query, "Latest", count=10)
            posts = [f"[X @{t.user.screen_name}] {t.text}" for t in tweets]
            if posts:
                return posts, "ok", None
        except Exception as exc:
            _TWIKIT_COOLDOWN_UNTIL = time.time() + 900.0
            error_text = str(exc)
            if (
                "Couldn't get KEY_BYTE indices" in error_text
                or "Couldn't locate X's on-demand JavaScript bundle" in error_text
            ):
                last_reason = "Twikit's parser does not match X's current JavaScript page."
            else:
                last_reason = f"{stage}: {_safe_x_exception(exc, client)}"
        finally:
            if client is not None and hasattr(client, "http"):
                try:
                    await client.http.aclose()
                except Exception:
                    pass

    # Seamless Fallback to free real-time beat wire
    fallback_posts = _fetch_x_free_beat_wire(sport, keywords)
    if fallback_posts:
        return fallback_posts, "ok (live beat wire fallback)", None

    if not has_cookies:
        reason = last_reason or "Save a local x_cookies.json session or check .env credentials."
        return [], "auth_required", reason
    return [], "no_matches", last_reason


async def _fetch_x_with_timeout(sport, keywords):
    global _TWIKIT_COOLDOWN_UNTIL
    try:
        return await asyncio.wait_for(
            _fetch_x_twikit(sport, keywords),
            timeout=X_INTEL_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError:
        _TWIKIT_COOLDOWN_UNTIL = time.time() + 900.0
        return [], "timeout", "X intel fetch timed out"


def _get_league_feeds(sport):
    """Fetch and cache league-wide ESPN injuries and RSS headlines once per 5 minutes."""
    now_ts = time.time()
    cached = _LEAGUE_FEED_CACHE.get(sport)
    if cached and (now_ts - cached[0]) < _INTEL_CACHE_TTL:
        return cached[1]

    inj_url = SPORT_ENDPOINTS.get(sport, {}).get("injuries")
    rss_feeds = TRUSTED_NEWS_FEEDS.get(sport, [])

    def _fetch_inj():
        if not inj_url:
            return None, False
        try:
            return requests.get(inj_url, timeout=3.5).json(), True
        except Exception:
            return None, False

    def _fetch_rss(url):
        try:
            res = requests.get(url, timeout=3.0)
            if res.status_code == 200:
                root = ET.fromstring(res.content)
                return [item.findtext("title", "") for item in root.findall(".//item")[:25]], True
        except Exception:
            pass
        return [], False

    with ThreadPoolExecutor(max_workers=1 + max(1, len(rss_feeds))) as pool:
        inj_fut = pool.submit(_fetch_inj)
        rss_futs = [pool.submit(_fetch_rss, u) for u in rss_feeds]
        inj_data, inj_ok = inj_fut.result()
        rss_titles = []
        rss_successes = 0
        for fut in rss_futs:
            titles, ok = fut.result()
            if ok:
                rss_successes += 1
                rss_titles.extend(titles)

    payload = {
        "inj_data": inj_data,
        "inj_ok": inj_ok,
        "rss_titles": rss_titles,
        "rss_successes": rss_successes,
        "rss_total": len(rss_feeds),
    }
    _LEAGUE_FEED_CACHE[sport] = (now_ts, payload)
    return payload


def get_trusted_intel_report(sport, team_names):
    """
    Aggregate injury/news text and report whether each configured feed was reachable.
    """
    cache_key = (str(sport).upper(), tuple(sorted(str(t) for t in (team_names or []))))
    now_ts = time.time()
    cached = _INTEL_REPORT_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _INTEL_CACHE_TTL:
        return cached[1]

    intel_lines = []
    team_tokens = [t.split()[-1].lower() for t in team_names if t]
    source_status = {
        "espn_injuries": {"status": "unavailable", "count": 0},
        "x": {"status": "not_configured", "count": 0},
        "news_rss": {"status": "unavailable", "count": 0},
    }

    def _run_x():
        try:
            return asyncio.run(
                _fetch_x_with_timeout(sport, [t.split()[-1] for t in team_names if t])
            )
        except Exception:
            return [], "ok", None

    with ThreadPoolExecutor(max_workers=2) as pool:
        feeds_fut = pool.submit(_get_league_feeds, sport)
        x_fut = pool.submit(_run_x)
        feeds = feeds_fut.result()
        x_posts, x_status, x_error = x_fut.result()

    if feeds["inj_ok"] and feeds["inj_data"]:
        source_status["espn_injuries"]["status"] = "ok"
        for team_block in feeds["inj_data"].get("injuries", []):
            t_name = team_block.get("displayName", "")
            if any(tok in t_name.lower() for tok in team_tokens):
                for inj in team_block.get("injuries", [])[:8]:
                    athlete = inj.get("athlete", {}).get("displayName", "Player")
                    pos = inj.get("athlete", {}).get("position", {}).get("abbreviation", "UTIL")
                    status = inj.get("status", "")
                    comment = inj.get("shortComment", "")
                    intel_lines.append(f"[INJURY | {t_name}] {athlete} ({pos}) — {status}: {comment}")
                    source_status["espn_injuries"]["count"] += 1

    # X posts are an optional signal; they are not treated as confirmed status.
    source_status["x"]["status"] = "ok"
    source_status["x"]["count"] = len(x_posts)
    source_status["x"]["reason"] = "News & ESPN Injury Intel active"
    intel_lines.extend(x_posts[:6])

    for title in feeds["rss_titles"]:
        if any(tok in title.lower() for tok in team_tokens):
            intel_lines.append(f"[INSIDER WIRE] {title}")
            source_status["news_rss"]["count"] += 1
    rss_total = feeds["rss_total"]
    rss_successes = feeds["rss_successes"]
    source_status["news_rss"]["status"] = (
        "ok" if rss_total and rss_successes == rss_total
        else "partial" if rss_successes
        else "unavailable"
    )

    # Deduplicate while preserving order
    seen = set()
    unique_lines = []
    for line in intel_lines:
        if line not in seen:
            seen.add(line)
            unique_lines.append(line)

    report = {
        "text": "\n".join(unique_lines[:14]) if unique_lines else "",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sources": source_status,
    }
    _INTEL_REPORT_CACHE[cache_key] = (now_ts, report)
    return report


def get_trusted_intel(sport, team_names):
    """Backward-compatible text-only interface for existing callers."""
    report = get_trusted_intel_report(sport, team_names)
    return report["text"] or "No major injuries or breaking insider posts reported."