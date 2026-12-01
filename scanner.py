import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
import streamlit as st

st.set_page_config(
    page_title="Weather Copy-Trade Signal Scanner",
    page_icon="🌡️",
    layout="wide",
)

# ======================== FIXED STRATEGY CONSTANTS ========================
DEFAULT_WALLET = "BeresBalu"
DEFAULT_MULT = 0.05       # 5% vốn ví gốc ($50-$100 -> $2.5-$5.0)
DEFAULT_MIN_BET = 2.5     # Giữ nguyên ngưỡng lọc ví gốc >= $50 ($2.5 / 0.05)
DEFAULT_MAX_CAP = 5.0     # Khóa trần $5/kèo (tương ứng $100 ví gốc)

MIN_PROB = 0.45           # Sàn cửa dưới 45% (bỏ nhóm <40¢ thua lỗ)
MAX_PROB = 0.80           # Trần cửa trên 80% (bỏ nhóm >80¢ hòa vốn)
BASE_SLIP_CENTS = 2.0     # Trượt giá Maker tối đa cơ sở (2.0¢)
STALE_HOURS = 4.0         # Ví ngừng gom > 4h mà giá tăng -> chỉ kê Limit
HEDGE_MIN_USDC = 10.0     # Bỏ qua dust < $10 khi phát hiện Hedge 2 đầu
PARTIAL_EXIT_RATIO = 0.85
GAMMA_CACHE_TTL = 1200    # 20 phút

DATA_API = "https://data-api.polymarket.com"
GAMMA_API = "https://gamma-api.polymarket.com"
CLOB_API = "https://clob.polymarket.com"
STATE_FILE = "weather_signal_state.json"
VN_TZ = timezone(timedelta(hours=7))

EVM_RE = re.compile(r"^0x[a-fA-F0-9]{40}$")
TEMP_RE = re.compile(r"(temperature|°\s*[cf]\b|\d+\s*(?:°c|°f))", re.IGNORECASE)
DATE_MONTH_RE = re.compile(
    r"\bon\s+(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2})(?:,?\s*(\d{4}))?",
    re.IGNORECASE,
)
EVENT_SLUG_DATE_RE = re.compile(
    r"^(.+-on-(?:january|february|march|april|may|june|july|august|september|october|november|december)-\d{1,2}(?:-\d{4})?)(?:-.*)?$",
    re.IGNORECASE,
)
BRACKET_QUESTION_RE = re.compile(
    r"\bbe\s+(.+?)\s+on\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
    re.IGNORECASE,
)
BRACKET_TEMP_FALLBACK_RE = re.compile(
    r"([-+]?\d+(?:\.\d+)?(?:\s*(?:-|to)\s*[-+]?\d+(?:\.\d+)?)?\s*°\s*[cf](?:\s*or\s*(?:higher|above|more|lower|below|less))?)",
    re.IGNORECASE,
)

MONTH_MAP = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
}


# ======================== CITY TIME MANAGER ========================
class CityTimeManager:
    """Quản lý múi giờ UTC và đếm ngược đến 23:59:59 giờ địa phương (Resolve)."""

    CITY_UTC_OFFSET: dict[str, float] = {
        # Châu Á & Trung Đông
        "Tokyo": 9, "Seoul": 9, "Busan": 9,
        "Beijing": 8, "Chengdu": 8, "Chongqing": 8, "Shanghai": 8,
        "Shenzhen": 8, "Guangzhou": 8, "Wuhan": 8, "Qingdao": 8,
        "Hong Kong": 8, "Taipei": 8, "Kuala Lumpur": 8, "Singapore": 8, "Manila": 8,
        "Jakarta": 7, "Lucknow": 5.5, "Karachi": 5, "Jeddah": 3, "Tel Aviv": 2,
        # Châu Âu & Châu Phi
        "Moscow": 3, "Istanbul": 3, "Ankara": 3, "Helsinki": 2,
        "Warsaw": 1, "Munich": 1, "Amsterdam": 1,
        "Paris": 1, "Milan": 1, "Madrid": 1, "London": 0, "Cape Town": 2, "Lagos": 1,
        # Châu Mỹ & Châu Đại Dương
        "Toronto": -5, "New York": -5, "Miami": -5, "Atlanta": -5,
        "Chicago": -6, "Dallas": -6, "Austin": -6, "Houston": -6,
        "Mexico City": -6, "Panama City": -5, "Denver": -7,
        "Los Angeles": -8, "San Francisco": -8, "Seattle": -8,
        "Buenos Aires": -3, "São Paulo": -3, "Wellington": 12,
    }

    CITY_ALIASES: dict[str, str] = {
        "new york city": "New York",
        "nyc": "New York",
        "seoul (incheon)": "Seoul",
        "sao paulo": "São Paulo",
    }

    @classmethod
    def extract_city(cls, text: str) -> str:
        low = text.lower()
        for alias, canonical in cls.CITY_ALIASES.items():
            if alias in low:
                return canonical
        for city in sorted(cls.CITY_UTC_OFFSET.keys(), key=len, reverse=True):
            if city.lower() in low:
                return city
        return ""

    @classmethod
    def extract_target_date(cls, text: str, now_utc: datetime) -> datetime | None:
        m = DATE_MONTH_RE.search(text)
        if not m:
            return None
        month = MONTH_MAP[m.group(1).lower()]
        day = int(m.group(2))
        if m.group(3):
            year = int(m.group(3))
        else:
            year = now_utc.year
            if now_utc.month == 12 and month == 1:
                year += 1
            elif now_utc.month == 1 and month == 12:
                year -= 1
        try:
            return datetime(year, month, day)
        except ValueError:
            return None

    @classmethod
    def get_resolve_info(cls, text: str, fallback_end_ts: float | None = None) -> tuple[str, float | None, str]:
        """Trả về (city_name, hours_left, countdown_display)."""
        now_utc = datetime.now(timezone.utc)
        city = cls.extract_city(text)
        target_dt = cls.extract_target_date(text, now_utc)

        secs: float | None = None
        if city and target_dt is not None:
            offset = cls.CITY_UTC_OFFSET[city]
            city_now = (now_utc + timedelta(hours=offset)).replace(tzinfo=timezone.utc)
            resolve_dt = datetime(
                target_dt.year, target_dt.month, target_dt.day, 23, 59, 59, tzinfo=timezone.utc
            )
            secs = (resolve_dt - city_now).total_seconds()
        elif fallback_end_ts is not None:
            secs = fallback_end_ts - now_utc.timestamp()

        if secs is None:
            return city or "Weather", None, "—"
        if secs <= 0:
            return city or "Weather", 0.0, "🔴 Đã hết hạn"

        hours_left = secs / 3600.0
        h = int(secs // 3600)
        m = int((secs % 3600) // 60)
        if h >= 24:
            disp = f"⏳ {h // 24}d {h % 24}h"
        elif h > 0:
            disp = f"⏳ {h}h{m:02d}p"
        else:
            disp = f"🔴 {m}p"
        return city or "Weather", hours_left, disp


# ======================== HTTP & STATE PERSISTENCE ========================
@st.cache_resource
def get_session() -> requests.Session:
    sess = requests.Session()
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("https://", adapter)
    sess.headers.update({"Accept": "application/json", "User-Agent": "Weather-Signal-Scanner/1.3"})
    return sess


def load_entered(active_keys: set[str] | None = None) -> dict[str, float]:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, dict):
            return {}
        data = {str(k): float(v) for k, v in raw.items()}
        if active_keys is not None:
            data = {k: v for k, v in data.items() if k in active_keys}
        return data
    except Exception:
        return {}


def save_entered(entered: dict[str, float], active_keys: set[str] | None = None) -> None:
    try:
        to_save = {k: v for k, v in entered.items() if (active_keys is None or k in active_keys)}
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(to_save, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


# ======================== POLYMARKET API FETCHERS ========================
def resolve_wallet_input(raw_input: str) -> tuple[str, str, str]:
    """Chấp nhận 0x... hoặc @username / tên profile Polymarket."""
    s = raw_input.strip()
    if not s:
        return "", "", "Vui lòng nhập địa chỉ ví 0x... hoặc tên profile Polymarket."
    if EVM_RE.match(s):
        return s.lower(), f"{s[:6]}...{s[-4:]}", ""

    q = s.lstrip("@").strip()
    cache = st.session_state.setdefault("wallet_resolve_cache", {})
    if q.lower() in cache:
        addr, label = cache[q.lower()]
        return addr, label, ""

    sess = get_session()
    try:
        r = sess.get(
            f"{GAMMA_API}/public-search",
            params={"q": q, "search_profiles": "true", "limit_per_type": 10},
            timeout=10,
        )
        if r.ok:
            profiles = (r.json() or {}).get("profiles") or []
            for p in profiles:
                names = [
                    str(p.get(k) or "").strip()
                    for k in ("name", "pseudonym", "userName", "user_name", "username")
                ]
                pw = str(p.get("proxyWallet") or p.get("proxy_wallet") or p.get("address") or "").strip().lower()
                if EVM_RE.match(pw) and any(n.lower() == q.lower() for n in names if n):
                    label = next((n for n in names if n), q)
                    cache[q.lower()] = (pw, label)
                    return pw, label, ""
            for p in profiles:
                pw = str(p.get("proxyWallet") or p.get("proxy_wallet") or p.get("address") or "").strip().lower()
                if EVM_RE.match(pw):
                    label = str(p.get("name") or p.get("pseudonym") or q).strip()
                    cache[q.lower()] = (pw, label)
                    return pw, label, ""
    except Exception:
        pass

    return "", "", f"Không tìm thấy ví cho '{s}'. Hãy dán trực tiếp địa chỉ 0x... (42 ký tự)."


def fetch_open_positions(wallet: str) -> list[dict]:
    """Kéo vị thế OPEN theo chuẩn Polymarket Data API v2 (Cursor-only)."""
    sess = get_session()
    w = wallet.lower().strip()
    params: dict[str, Any] = {"user": w, "status": "OPEN", "limit": 500}
    results: list[dict] = []
    seen_cursors: set[str] = set()

    for _ in range(20):
        resp = sess.get(f"{DATA_API}/v2/positions", params=params, timeout=15)
        if resp.status_code == 429:
            time.sleep(1.5)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, list):
            results.extend(payload)
            break

        batch = payload.get("data") or []
        results.extend(batch)
        pag = payload.get("pagination") or {}
        nxt = pag.get("next_cursor") or payload.get("next_cursor")
        if not nxt or not pag.get("has_more", bool(nxt)) or nxt in seen_cursors or not batch:
            break
        seen_cursors.add(nxt)
        params = {"user": w, "status": "OPEN", "cursor": nxt}

    return results


def fetch_gamma_meta(cids: list[str], tids: list[str], cache: dict[str, dict]) -> dict[str, dict]:
    """Lấy event_title, event_slug, market_slug, bracket (groupItemTitle), endDate từ Gamma API."""
    sess = get_session()
    now_ts = time.time()
    need_cids: list[str] = []
    cid_to_tid: dict[str, str] = {}

    for cid, tid in zip(cids, tids):
        if not cid or cid in cid_to_tid:
            continue
        meta = cache.get(cid)
        if (
            meta is None
            or (now_ts - float(meta.get("fetched_at", 0))) > GAMMA_CACHE_TTL
            or "market_slug" not in meta
        ):
            need_cids.append(cid)
            cid_to_tid[cid] = tid

    def _store(items: list[dict], found: set[str]) -> None:
        for m in items:
            if not isinstance(m, dict):
                continue
            mcid = str(m.get("conditionId") or m.get("condition_id") or "").strip()
            if not mcid:
                continue
            evs = m.get("events") or []
            ev = evs[0] if (isinstance(evs, list) and evs and isinstance(evs[0], dict)) else {}
            cache[mcid] = {
                "event_title": str(ev.get("title") or m.get("groupItemTitle") or "").strip(),
                "event_slug": str(ev.get("slug") or "").strip(),
                "market_slug": str(m.get("slug") or "").strip(),
                "bracket": str(m.get("groupItemTitle") or "").strip(),
                "end_date": m.get("endDate") or ev.get("endDate"),
                "fetched_at": now_ts,
            }
            found.add(mcid)

    unresolved: list[str] = []
    for i in range(0, len(need_cids), 30):
        chunk = need_cids[i : i + 30]
        found: set[str] = set()
        try:
            r = sess.get(f"{GAMMA_API}/markets", params={"condition_ids": chunk, "limit": 40}, timeout=12)
            if r.ok:
                d = r.json()
                _store(d if isinstance(d, list) else (d.get("data") or []), found)
        except Exception:
            pass
        unresolved.extend(c for c in chunk if c not in found)

    if unresolved:
        t_fallback = [cid_to_tid[c] for c in unresolved if cid_to_tid.get(c)]
        for i in range(0, len(t_fallback), 30):
            chunk_t = t_fallback[i : i + 30]
            try:
                r = sess.get(f"{GAMMA_API}/markets", params={"clob_token_ids": chunk_t, "limit": 40}, timeout=12)
                if r.ok:
                    d = r.json()
                    _store(d if isinstance(d, list) else (d.get("data") or []), set())
            except Exception:
                pass

    return cache


def fetch_clob_books(token_ids: list[str]) -> dict[str, dict]:
    """Kéo sổ lệnh CLOB (/books POST) chỉ cho các kèo đã qua bộ lọc."""
    sess = get_session()
    tids = list(dict.fromkeys(t for t in token_ids if t))
    books: dict[str, dict] = {}
    for i in range(0, len(tids), 50):
        chunk = tids[i : i + 50]
        try:
            r = sess.post(f"{CLOB_API}/books", json=[{"token_id": t} for t in chunk], timeout=12)
            if r.ok:
                d = r.json()
                for b in (d if isinstance(d, list) else (d.get("data") or [])):
                    if isinstance(b, dict):
                        aid = str(b.get("asset_id") or b.get("token_id") or "").strip()
                        if aid:
                            books[aid] = b
        except Exception:
            pass
    return books


# ======================== HELPERS ========================
def sf(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def to_epoch(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        v = float(raw)
        if not math.isnan(v) and not math.isinf(v) and v > 0:
            return v / 1000.0 if v > 1e11 else v
    except Exception:
        pass
    try:
        dt = pd.to_datetime(raw, utc=True)
        return None if pd.isna(dt) else float(dt.timestamp())
    except Exception:
        return None


def floor_tick(price: float, tick: float) -> float:
    t = tick if (0.0 < tick <= 0.05) else 0.01
    return max(t, min(round(math.floor((price + 1e-9) / t) * t, 4), round(1.0 - t, 4)))


def calc_weather_taker_be(avg_p: float) -> float:
    """Giá Ask tối đa để Taker hòa vốn sau phí Weather 1% * p * (1 - p)."""
    if avg_p <= 0.0:
        return 0.01
    return max(0.01, min(50.5 - math.sqrt(max(0.0, 2550.25 - 100.0 * avg_p)), 0.99))


def fmt_age(raw_ts: Any, now_ts: float) -> tuple[str, float | None]:
    ts = to_epoch(raw_ts)
    if ts is None:
        return "—", None
    diff = max(0.0, now_ts - ts)
    mins = int(diff // 60)
    if mins < 1:
        return "Vừa xong ⚡", diff / 3600.0
    if mins < 60:
        return f"{mins}p trước", diff / 3600.0
    h = mins // 60
    return (f"{h}h{mins % 60:02d}p", diff / 3600.0) if h < 24 else (f"{h // 24}d {h % 24}h", diff / 3600.0)


def normalize_weather_event_slug(slug: str) -> str:
    """Cắt bỏ hậu tố mốc nhiệt độ (vd: -14c, -58-59f, -or-higher) để lấy event_slug cha."""
    s = slug.strip().strip("/")
    if not s:
        return ""
    m = EVENT_SLUG_DATE_RE.match(s)
    return m.group(1) if m else s


def extract_bracket_label(gamma_bracket: str, full_title: str) -> str:
    """Trích xuất nhãn ô nhiệt độ chính xác (vd: 4°C, 12–13°C, 58-59°F, 14°C or higher)."""
    gb = gamma_bracket.strip()
    if gb:
        return gb
    m_q = BRACKET_QUESTION_RE.search(full_title)
    if m_q:
        return m_q.group(1).strip()
    m_t = BRACKET_TEMP_FALLBACK_RE.search(full_title)
    if m_t:
        return m_t.group(1).strip()
    return "—"


# ======================== CORE SCANNER ENGINE ========================
def scan_weather_signals(
    wallet: str,
    mult: float,
    min_bet: float,
    max_cap: float,
    min_resolve_hours: float,
    open_positions: list[dict],
) -> dict[str, Any]:
    now_ts = datetime.now(timezone.utc).timestamp()

    # Bước 0: Loại sạch xác vị thế 0¢/100¢ TRƯỚC khi gọi Gamma API để tăng tốc & dọn bảng
    alive_raw: list[tuple[dict, float, float, float, float, bool]] = []
    seen_keys: set[str] = set()
    drop_dead = 0

    for p in open_positions:
        cid = str(p.get("condition_id") or p.get("conditionId") or "").strip()
        tid = str(p.get("token_id") or p.get("asset") or "").strip()
        outcome = str(p.get("outcome") or p.get("side") or "").strip()
        pos_key = f"{wallet[:10]}_{cid}_{tid}_{outcome}"
        if pos_key in seen_keys:
            continue
        seen_keys.add(pos_key)

        avg_p = sf(p.get("avg_price") or p.get("avgPrice"))
        cur_p = sf(p.get("current_price") or p.get("curPrice"))
        cur_sz = sf(p.get("current_size") or p.get("size"))
        cur_val = sf(p.get("current_value") or p.get("currentValue"))
        if cur_p <= 0 and cur_sz > 0 and cur_val > 0:
            cur_p = cur_val / cur_sz

        if not (0.02 < cur_p < 0.98):
            drop_dead += 1
            continue

        hist_cost = sf(p.get("entry_cost_usdc") or p.get("initial_value") or p.get("initialValue"))
        live_cost = cur_sz * avg_p if (cur_sz > 0 and avg_p > 0) else 0.0
        cost = live_cost if live_cost > 0 else hist_cost
        is_partial = hist_cost > 0 and live_cost > 0 and live_cost < hist_cost * PARTIAL_EXIT_RATIO
        alive_raw.append((p, avg_p, cur_p, cost, cur_val, is_partial))

    cids = [str(p.get("condition_id") or p.get("conditionId") or "").strip() for p, *_ in alive_raw]
    tids = [str(p.get("token_id") or p.get("asset") or "").strip() for p, *_ in alive_raw]
    gamma_cache = fetch_gamma_meta(cids, tids, st.session_state["gamma_cache"])

    rows: list[dict] = []
    cid_outcomes: dict[str, set[str]] = {}

    for p, avg_p, cur_p, cost, cur_val, is_partial in alive_raw:
        cid = str(p.get("condition_id") or p.get("conditionId") or "").strip()
        tid = str(p.get("token_id") or p.get("asset") or "").strip()
        title = str(p.get("title") or p.get("question") or "").strip()
        outcome = str(p.get("outcome") or p.get("side") or "").strip()
        pos_key = f"{wallet[:10]}_{cid}_{tid}_{outcome}"

        meta = gamma_cache.get(cid, {})
        ev_title = meta.get("event_title", "")
        bracket = extract_bracket_label(meta.get("bracket", ""), title)

        event_slug = str(
            p.get("event_slug")
            or p.get("eventSlug")
            or meta.get("event_slug")
            or ""
        ).strip()
        market_slug = str(
            meta.get("market_slug")
            or p.get("slug")
            or ""
        ).strip()

        if not event_slug and market_slug:
            event_slug = normalize_weather_event_slug(market_slug)

        if event_slug and market_slug and market_slug != event_slug:
            market_url = f"https://polymarket.com/event/{event_slug}/{market_slug}"
        elif event_slug:
            market_url = f"https://polymarket.com/event/{event_slug}"
        else:
            market_url = "https://polymarket.com"

        combined = f"{title} | {ev_title}"
        is_weather = bool(TEMP_RE.search(combined))
        end_ts = to_epoch(meta.get("end_date"))
        city, hours_left, countdown = CityTimeManager.get_resolve_info(combined, fallback_end_ts=end_ts)

        # Kèo đã qua giờ Resolve địa phương -> ẩn chung nhóm xác/hết hạn
        if hours_left is not None and hours_left <= 0:
            drop_dead += 1
            continue

        if cid and (cost >= HEDGE_MIN_USDC or cur_val >= 5.0):
            cid_outcomes.setdefault(cid, set()).add(outcome)

        ago_str, age_h = fmt_age(
            p.get("last_event_at") or p.get("updated_at") or p.get("created_at"), now_ts
        )

        rows.append(
            {
                "pos_key": pos_key,
                "cid": cid,
                "tid": tid,
                "city": city,
                "bracket": bracket,
                "title": title,
                "ev_title": ev_title,
                "outcome": outcome,
                "url": market_url,
                "is_weather": is_weather,
                "avg_p": avg_p,
                "cur_p": cur_p,
                "cost": cost,
                "is_partial": is_partial,
                "hours_left": hours_left,
                "countdown": countdown,
                "ago_str": ago_str,
                "age_h": age_h,
            }
        )

    funnel = {
        "total_open": len(seen_keys),
        "drop_dead": drop_dead,   # Xác 0¢/100¢ hoặc Đã hết hạn (ẩn hẳn)
        "alive": len(rows),       # Kèo thực sự đang sống
        "drop_clean": 0,          # Sát giờ Resolve (<18h) / Hedge 2 đầu
        "drop_scope": 0,          # Ngoài Weather hoặc cửa No
        "drop_sizing": 0,         # Vốn ví nhỏ hoặc ngoài dải 45-80%
    }

    passed: list[dict] = []
    skipped: list[dict] = []

    for r in rows:
        gate = ""
        gate_rank = 9
        reason = ""
        is_hedged = bool(r["cid"]) and len(cid_outcomes.get(r["cid"], set())) >= 2
        raw_bet = r["cost"] * mult
        too_close = r["hours_left"] is not None and r["hours_left"] < min_resolve_hours

        if too_close:
            gate, gate_rank, reason = "Cửa 1: Sát giờ", 2, f"Sát giờ Resolve ({r['countdown']} < {min_resolve_hours:.0f}h)"
            funnel["drop_clean"] += 1
        elif is_hedged:
            gate, gate_rank, reason = "Cửa 1: Hedge", 3, "Ví gốc Hedge 2 đầu"
            funnel["drop_clean"] += 1
        elif not r["is_weather"]:
            gate, gate_rank, reason = "Cửa 2: Phạm vi", 4, "Không phải kèo Weather nhiệt độ"
            funnel["drop_scope"] += 1
        elif r["outcome"].lower() != "yes":
            gate, gate_rank, reason = "Cửa 2: Phạm vi", 3, f"Chặn cửa {r['outcome']} (Chỉ theo Yes)"
            funnel["drop_scope"] += 1
        elif raw_bet < min_bet:
            gate, gate_rank, reason = "Cửa 3: Vốn & Giá", 1, f"Vốn ví nhỏ (${r['cost']:,.1f} → ${raw_bet:.2f} < ${min_bet:.1f})"
            funnel["drop_sizing"] += 1
        elif r["avg_p"] < MIN_PROB or r["avg_p"] > MAX_PROB:
            gate, gate_rank, reason = "Cửa 3: Vốn & Giá", 1, f"Ngoài dải 45–80% ({r['avg_p'] * 100:.1f}¢)"
            funnel["drop_sizing"] += 1

        if reason:
            r["gate"] = gate
            r["gate_rank"] = gate_rank
            r["reason"] = reason
            skipped.append(r)
        else:
            r["target_bet"] = round(min(raw_bet, max_cap), 2)
            passed.append(r)

    books = fetch_clob_books([r["tid"] for r in passed])
    valid_list: list[dict] = []
    slip_list: list[dict] = []

    for r in passed:
        avg_p = r["avg_p"]
        target_bet = r["target_bet"]

        dyn_slip = min(BASE_SLIP_CENTS, max(0.5, round(10.0 * (1.0 - avg_p), 1)))
        max_maker_p = min(avg_p + dyn_slip / 100.0, 0.99)
        taker_be_p = calc_weather_taker_be(avg_p)

        book = books.get(r["tid"], {})
        tick = sf(book.get("tick_size"), 0.01)
        if not (0.0 < tick <= 0.05):
            tick = 0.01

        asks = sorted(
            [
                (sf(a.get("price")), sf(a.get("size")))
                for a in (book.get("asks") or [])
                if sf(a.get("price")) > 0 and sf(a.get("size")) > 0
            ],
            key=lambda x: x[0],
        )
        best_bid = max(
            (sf(b.get("price")) for b in (book.get("bids") or []) if sf(b.get("size")) > 0),
            default=0.0,
        )

        if asks:
            best_ask = asks[0][0]
            taker_liq = sum(ap * sz for ap, sz in asks if ap <= taker_be_p + 1e-6)
            empty_ask = False
        else:
            best_ask = r["cur_p"] if (0.02 < r["cur_p"] < 0.98) else avg_p
            taker_liq = 0.0
            empty_ask = True

        slip_c = round((best_ask - avg_p) * 100.0, 1)
        is_over_slip = (not empty_ask) and (slip_c > dyn_slip)
        is_stale_chase = r["age_h"] is not None and r["age_h"] > STALE_HOURS and slip_c > 0.5

        if is_stale_chase:
            raw_lim = min(avg_p, max_maker_p, best_ask - tick) if not empty_ask else min(avg_p, max_maker_p)
        elif not empty_ask and not is_over_slip:
            raw_lim = min((best_bid + tick) if best_bid > 0 else (best_ask - tick), best_ask - tick, max_maker_p)
        else:
            raw_lim = min((best_bid + tick) if best_bid > 0 else max_maker_p, max_maker_p)
            if not empty_ask:
                raw_lim = min(raw_lim, best_ask - tick)

        rec_lim_p = floor_tick(raw_lim, tick)
        rec_lim_c = round(rec_lim_p * 100.0, 1)
        is_taker_ok = (
            (not empty_ask)
            and (not is_stale_chase)
            and (best_ask <= taker_be_p + 1e-6)
            and (taker_liq >= target_bet)
        )

        tags: list[str] = []
        if empty_ask:
            tags.append(f"📋 Trống Ask → Kê {rec_lim_c:.1f}¢")
        elif is_over_slip:
            tags.append(f"🟡 Quá trượt → Kê {rec_lim_c:.1f}¢")
        elif is_stale_chase:
            tags.append(f"⏳ Cũ ({r['age_h']:.1f}h) → Kê {rec_lim_c:.1f}¢")
        elif is_taker_ok:
            tags.append(f"⚡ MUA NGAY (≤{taker_be_p * 100:.1f}¢)")
        else:
            tags.append(f"🎯 KÊ LIMIT {rec_lim_c:.1f}¢")

        if r["is_partial"]:
            tags.append("⚠️ Ví đã xả bớt")

        r["best_ask_c"] = round(best_ask * 100.0, 1)
        r["avg_c"] = round(avg_p * 100.0, 1)
        r["slip_c"] = slip_c
        r["rec_lim_c"] = rec_lim_c
        r["base_action"] = " | ".join(tags)

        (slip_list if is_over_slip else valid_list).append(r)

    skipped_df = pd.DataFrame(skipped)
    if not skipped_df.empty:
        skipped_df = skipped_df.sort_values(["gate_rank", "cost"], ascending=[True, False]).reset_index(drop=True)

    return {
        "valid": pd.DataFrame(valid_list),
        "slip": pd.DataFrame(slip_list),
        "skipped": skipped_df,
        "funnel": funnel,
    }


def apply_entered_state(df: pd.DataFrame, entered: dict[str, float], min_bet: float) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    flags, to_place, actions = [], [], []
    for _, r in out.iterrows():
        pk = r["pos_key"]
        target = float(r["target_bet"])
        if pk in entered:
            prev = float(entered[pk])
            delta = round(target - prev, 2)
            if delta >= min_bet - 1e-6:
                flags.append(False)
                to_place.append(delta)
                actions.append(f"➕ BƠM +${delta:.2f} (đã vào ${prev:.2f}) | {r['base_action']}")
            else:
                flags.append(True)
                to_place.append(0.0)
                actions.append(f"✅ Đã đủ (${prev:.2f})")
        else:
            flags.append(False)
            to_place.append(target)
            actions.append(r["base_action"])
    out["entered"] = flags
    out["bet_now"] = to_place
    out["action"] = actions
    return out.sort_values(["entered", "bet_now"], ascending=[True, False]).reset_index(drop=True)


# ======================== SESSION & SIDEBAR ========================
for k, v in [
    ("entered", load_entered()),
    ("ver", 0),
    ("res", None),
    ("last_scan", None),
    ("resolved_info", ("", "")),
    ("gamma_cache", {}),
]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("⚙️ Vốn & Ví Theo Dõi")
    wallet_in = st.text_input(
        "Ví Whale (0x... hoặc @username)",
        value=DEFAULT_WALLET,
        help="Nhập thẳng BeresBalu hoặc dán địa chỉ 0x...",
    ).strip()
    mult_in = st.number_input(
        "Hệ số nhân vốn",
        min_value=0.01,
        max_value=1.00,
        value=DEFAULT_MULT,
        step=0.01,
        format="%.2f",
        help="0.05x = vào 5% vốn ví gốc ($50–$100 -> $2.5–$5.0)",
    )
    c1, c2 = st.columns(2)
    min_in = c1.number_input("Min ($)", min_value=1.0, value=DEFAULT_MIN_BET, step=0.5, format="%.1f")
    cap_in = c2.number_input("Trần ($)", min_value=2.0, value=DEFAULT_MAX_CAP, step=0.5, format="%.1f")
    min_res_h = st.number_input(
        "Chặn sát giờ Resolve (h)",
        min_value=0.0,
        max_value=36.0,
        value=18.0,
        step=2.0,
        help="Ví gốc luôn vào sớm (~37h trước resolve). Chặn <18h để tránh đu intraday.",
    )

    min_whale = min_in / mult_in if mult_in > 0 else 0
    max_whale = cap_in / mult_in if mult_in > 0 else 0

    st.divider()
    st.subheader("🔒 Bộ Lọc Đang Chạy")
    st.markdown(
        f"""
* **Loại kèo:** Chỉ **WEATHER_TEMP — Cửa Yes**
* **Vốn ví gốc:** `${min_whale:,.0f} – ${max_whale:,.0f}` ➔ **`${min_in:.1f} – ${cap_in:.1f}`**
* **Dải giá mua:** `45% – 80%`
* **Phí Taker Weather:** `1%` (`0.01 × p × (1 - p)`)
* **Bảo vệ:** Tự ẩn xác `0¢/100¢` & hết hạn; chặn `< {min_res_h:.0f}h` Resolve, Hedge 2 đầu, trượt `> {BASE_SLIP_CENTS:.1f}¢` & kèo cũ `> {STALE_HOURS:.0f}h`
"""
    )

    if st.session_state["entered"]:
        st.divider()
        if st.button(f"🧹 Xóa dấu Đã vào ({len(st.session_state['entered'])})", use_container_width=True):
            st.session_state["entered"] = {}
            st.session_state["ver"] += 1
            save_entered({}, set())
            st.rerun()


# ======================== MAIN DASHBOARD ========================
st.title("🌡️ Weather Copy-Trade Signal Scanner")

with st.expander("📖 Xem nhanh cơ chế vận hành (Chỉ đọc)", expanded=False):
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown("**1. Dọn rác & Vệ sinh**\n- Tự ẩn xác `0¢/100¢` & kèo đã hết hạn\n- Bỏ kèo sát giờ Resolve địa phương\n- Bỏ kèo ví gốc Hedge 2 đầu")
    g2.markdown("**2. Phạm vi Weather**\n- Chỉ quét kèo nhiệt độ (`WEATHER_TEMP`)\n- Khóa cứng cửa **Yes** (bỏ cửa `No`)")
    g3.markdown(f"**3. Lọc vốn & dải giá**\n- Ví gốc giữ ≥ `${min_whale:,.0f}` (tương ứng `${min_in:.1f}` ở `{mult_in:.2f}x`)\n- Giá ví gốc trong `45¢ – 80¢`\n- Trần `${cap_in:.1f}` / kèo")
    g4.markdown("**4. Soi sổ lệnh CLOB**\n- ⚡ MUA NGAY: Ask ≤ mức hòa vốn phí `1%`\n- 🎯 KÊ LIMIT: Kê chờ để tiết kiệm spread\n- 🟡 QUÁ TRƯỢT: Đẩy xuống bảng 2, cấm đu giá")

b_col, t_col = st.columns([2, 3])
if b_col.button("🚀 QUÉT TÍN HIỆU NGAY", type="primary", use_container_width=True) or st.session_state["res"] is None:
    resolved_addr, resolved_label, err = resolve_wallet_input(wallet_in)
    if err:
        st.error(err)
    else:
        with st.spinner(f"Đang quét vị thế Weather của {resolved_label}..."):
            try:
                raw_open = fetch_open_positions(resolved_addr)
                st.session_state["res"] = scan_weather_signals(
                    resolved_addr, mult_in, min_in, cap_in, min_res_h, raw_open
                )
                st.session_state["resolved_info"] = (resolved_addr, resolved_label)
                st.session_state["last_scan"] = datetime.now(VN_TZ).strftime("%H:%M:%S • %d/%m/%Y")
                active_k = set()
                for key_df in ("valid", "slip"):
                    if not st.session_state["res"][key_df].empty:
                        active_k.update(st.session_state["res"][key_df]["pos_key"].tolist())
                st.session_state["entered"] = load_entered(active_k)
            except Exception as exc:
                st.error(f"Lỗi kết nối API: {exc}")

if st.session_state["last_scan"]:
    r_addr, r_lbl = st.session_state["resolved_info"]
    t_col.info(f"🕒 Quét lúc: **{st.session_state['last_scan']}** • **{r_lbl}** (`{r_addr[:6]}...{r_addr[-4:]}`)")

res = st.session_state["res"]
if res is not None:
    entered_map = st.session_state["entered"]
    valid_df = apply_entered_state(res["valid"], entered_map, min_in)
    slip_df = apply_entered_state(res["slip"], entered_map, min_in)
    skipped_df = res["skipped"]
    fn = res.get("funnel", {"total_open": 0, "drop_dead": 0, "alive": 0, "drop_clean": 0, "drop_scope": 0, "drop_sizing": 0})

    active_all = set(valid_df["pos_key"].tolist() if not valid_df.empty else []) | set(
        slip_df["pos_key"].tolist() if not slip_df.empty else []
    )
    need_cnt = int((~valid_df["entered"]).sum()) if not valid_df.empty else 0
    need_usd = float(valid_df.loc[~valid_df["entered"], "bet_now"].sum()) if not valid_df.empty else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("🟢 Kèo Weather cần vào", f"{need_cnt} / {len(valid_df)}")
    m2.metric("💰 Vốn cần vào ($)", f"${need_usd:.2f}")
    m3.metric("🟡 Chờ Limit (quá trượt)", len(slip_df))

    st.caption(
        f"**Phễu lọc kỳ này:** Tổng OPEN `{fn['total_open']}` *(ẩn `{fn['drop_dead']}` xác 0¢/Hết hạn)* ➔ "
        f"**Đang sống `{fn['alive']}`** ➔ "
        f"Sát giờ/Hedge `-{fn['drop_clean']}` ➔ "
        f"Ngoài Weather / Cửa No `-{fn['drop_scope']}` ➔ "
        f"Ngoài 45–80% / <Min `-{fn['drop_sizing']}` ➔ "
        f"**Đạt chuẩn `{len(valid_df) + len(slip_df)}`**"
    )

    def render_table(df_in: pd.DataFrame, key_prefix: str, chk_label: str) -> None:
        cols = [
            "pos_key", "entered", "city", "bracket", "bet_now", "action",
            "avg_c", "best_ask_c", "slip_c", "rec_lim_c", "cost", "countdown", "ago_str", "title", "url", "target_bet",
        ]
        disp = df_in[cols].copy()
        edited = st.data_editor(
            disp,
            key=f"{key_prefix}_{st.session_state['ver']}",
            use_container_width=True,
            hide_index=True,
            column_order=[
                "entered", "city", "bracket", "bet_now", "action",
                "avg_c", "best_ask_c", "slip_c", "rec_lim_c", "cost", "countdown", "ago_str", "title", "url",
            ],
            column_config={
                "entered": st.column_config.CheckboxColumn(chk_label, default=False),
                "city": st.column_config.TextColumn("Thành phố", width="small"),
                "bracket": st.column_config.TextColumn("🌡️ Ô nhiệt độ", width="small"),
                "bet_now": st.column_config.NumberColumn("Vào ($)", format="$%.2f"),
                "action": st.column_config.TextColumn("Hướng dẫn", width="medium"),
                "avg_c": st.column_config.NumberColumn("Ví gốc", format="%.1f¢"),
                "best_ask_c": st.column_config.NumberColumn("Ask", format="%.1f¢"),
                "slip_c": st.column_config.NumberColumn("Trượt", format="%+.1f¢"),
                "rec_lim_c": st.column_config.NumberColumn("Kê Limit", format="%.1f¢"),
                "cost": st.column_config.NumberColumn("Vốn ví", format="$%,.1f"),
                "countdown": st.column_config.TextColumn("Resolve", width="small"),
                "ago_str": st.column_config.TextColumn("Gom gần nhất", width="small"),
                "title": st.column_config.TextColumn("Kèo đầy đủ (Yes)", width="medium"),
                "url": st.column_config.LinkColumn("Link", display_text="Mở ↗"),
            },
            disabled=[c for c in cols if c != "entered"],
        )
        new_chk = set(edited.loc[edited["entered"], "pos_key"])
        old_chk = set(disp.loc[disp["entered"], "pos_key"])
        if new_chk != old_chk:
            t_map = dict(zip(disp["pos_key"], disp["target_bet"]))
            for pk in new_chk - old_chk:
                entered_map[pk] = float(t_map.get(pk, 0.0))
            for pk in old_chk - new_chk:
                entered_map.pop(pk, None)
            st.session_state["entered"] = entered_map
            st.session_state["ver"] += 1
            save_entered(entered_map, active_all)
            st.rerun()

    st.subheader(f"🟢 1. Kèo Weather Hợp Lệ Vào Ngay ({len(valid_df)})")
    if valid_df.empty:
        st.info("Chưa có kèo Weather nào đạt điều kiện.")
    else:
        render_table(valid_df, "valid", "✅ Đã vào")

    if not slip_df.empty:
        st.subheader(f"🟡 2. Quá Trượt Giá — Chỉ Kê Limit Chờ ({len(slip_df)})")
        render_table(slip_df, "slip", "✅ Đã kê")

    if not skipped_df.empty:
        with st.expander(
            f"⚪ Xem chi tiết {len(skipped_df)} kèo ĐANG SỐNG bị lọc bỏ (đã ẩn {fn['drop_dead']} xác 0¢/Hết hạn)",
            expanded=False,
        ):
            d_sk = skipped_df[["gate", "city", "bracket", "title", "outcome", "cost", "avg_p", "countdown", "reason", "url"]].copy()
            d_sk["avg_p"] = (d_sk["avg_p"] * 100.0).round(1)
            st.dataframe(
                d_sk,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "gate": "Cửa lọc chặn",
                    "city": "Thành phố",
                    "bracket": "🌡️ Ô nhiệt độ",
                    "title": "Kèo",
                    "outcome": "Cửa",
                    "cost": st.column_config.NumberColumn("Vốn ví", format="$%,.1f"),
                    "avg_p": st.column_config.NumberColumn("Giá mua", format="%.1f¢"),
                    "countdown": "Resolve",
                    "reason": "Lý do cụ thể",
                    "url": st.column_config.LinkColumn("Link", display_text="Mở ↗"),
                },
            )
