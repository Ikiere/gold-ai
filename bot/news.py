import json
import logging
import os
import urllib.request
from datetime import datetime, timezone, timedelta

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

class NewsFilter:
    """
    Economic Calendar News Filter:
    Fetches weekly high-impact events for USD, GBP, JPY and blocks trade entry
    during volatile news windows (e.g. +/- 15 minutes around high-impact events).
    """
    def __init__(
        self,
        enabled: bool = True,
        blackout_mins_before: int = 15,
        blackout_mins_after: int = 15,
        cache_path: str = "data/calendar_cache.json",
        cache_expiry_hours: float = 12.0,
    ):
        self.enabled = enabled
        self.blackout_before = timedelta(minutes=blackout_mins_before)
        self.blackout_after = timedelta(minutes=blackout_mins_after)
        self.cache_path = cache_path
        self.cache_expiry = timedelta(hours=cache_expiry_hours)
        self.events: list[dict] = []
        self.last_fetch: datetime | None = None

        if self.enabled:
            self._load_or_fetch()

    def _ensure_data_dir(self):
        d = os.path.dirname(self.cache_path)
        if d and not os.path.exists(d):
            os.makedirs(d, exist_ok=True)

    def _load_cache(self) -> bool:
        if not os.path.exists(self.cache_path):
            return False
        try:
            mtime = datetime.fromtimestamp(os.path.getmtime(self.cache_path), tz=timezone.utc)
            if datetime.now(timezone.utc) - mtime > self.cache_expiry:
                return False
            with open(self.cache_path, "r", encoding="utf-8") as f:
                self.events = json.load(f)
            self.last_fetch = mtime
            return True
        except Exception as e:
            logging.warning("NewsFilter: Could not load cache: %s", e)
            return False

    def _save_cache(self, data: list[dict]):
        try:
            self._ensure_data_dir()
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        except Exception as e:
            logging.warning("NewsFilter: Could not save cache: %s", e)

    def _fetch_calendar(self):
        req = urllib.request.Request(
            CALENDAR_URL,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AntigravityTradingBot/2.0"}
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                # Filter to only High-impact events for currencies we care about
                relevant_currencies = {"USD", "GBP", "JPY", "ALL"}
                filtered = []
                for ev in data:
                    country = str(ev.get("country", "")).upper()
                    impact = str(ev.get("impact", "")).capitalize()
                    if country in relevant_currencies and impact in {"High", "Holiday"}:
                        filtered.append(ev)
                self.events = filtered
                self.last_fetch = datetime.now(timezone.utc)
                self._save_cache(filtered)
                logging.info("NewsFilter: Economic calendar updated (%d high-impact events loaded)", len(filtered))
        except Exception as e:
            logging.warning("NewsFilter: Calendar fetch failed (%s). Using existing cache if available.", e)

    def _load_or_fetch(self):
        if not self._load_cache():
            self._fetch_calendar()

    @staticmethod
    def _parse_event_datetime(ev: dict) -> datetime | None:
        """Parses ISO-8601 date string e.g. 2026-10-13T12:30:00-04:00 into UTC datetime."""
        date_str = ev.get("date")
        if not date_str:
            return None
        try:
            dt = datetime.fromisoformat(date_str)
            return dt.astimezone(timezone.utc)
        except Exception:
            return None

    def check_blackout(self, symbol_name: str, now_utc: datetime | None = None) -> tuple[bool, str]:
        """
        Checks if symbol is currently in an economic news blackout window.
        Returns (is_blackout: bool, reason: str).
        """
        if not self.enabled:
            return False, "News filter disabled"

        if now_utc is None:
            now_utc = datetime.now(timezone.utc)

        # Periodically refresh if cache expired
        if self.last_fetch and (now_utc - self.last_fetch > self.cache_expiry):
            self._fetch_calendar()

        base = symbol_name.upper()
        if "XAU" in base or "GOLD" in base:
            target_currencies = {"USD", "ALL"}
        elif "GBP" in base and "JPY" in base:
            target_currencies = {"GBP", "JPY", "ALL"}
        else:
            target_currencies = {"USD", "GBP", "JPY", "ALL"}

        for ev in self.events:
            ev_country = str(ev.get("country", "")).upper()
            if ev_country not in target_currencies:
                continue

            ev_time = self._parse_event_datetime(ev)
            if ev_time is None:
                continue

            window_start = ev_time - self.blackout_before
            window_end = ev_time + self.blackout_after

            if window_start <= now_utc <= window_end:
                title = ev.get("title", "High-Impact Event")
                total_sec = int((ev_time - now_utc).total_seconds())
                if total_sec >= 0:
                    mins = total_sec // 60
                    secs = total_sec % 60
                    event_time_str = ev_time.strftime("%H:%M:%S")
                    timing_str = f"starts in {mins}m {secs:02d}s (at {event_time_str} UTC)"
                else:
                    past_sec = abs(total_sec)
                    mins_past = past_sec // 60
                    secs_past = past_sec % 60
                    rem_sec = max(0, int((window_end - now_utc).total_seconds()))
                    rem_mins = rem_sec // 60
                    rem_secs = rem_sec % 60
                    release_time_str = window_end.strftime("%H:%M:%S")
                    timing_str = (
                        f"occurred {mins_past}m {secs_past:02d}s ago | "
                        f"{rem_mins}m {rem_secs:02d}s remaining in post-news buffer until release at {release_time_str} UTC"
                    )
                return True, f"High-Impact News Blackout [{ev_country}]: '{title}' ({timing_str})"

        return False, "No active news blackout"
