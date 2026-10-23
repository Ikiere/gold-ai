from datetime import datetime, timezone

class SessionFilter:
    """
    Validates whether the current UTC time is within acceptable trading sessions
    and outside of broker rollover spread spike windows.
    """
    def __init__(
        self,
        enabled: bool = True,
        allowed_hours_utc: str = "07:00-19:00",
        rollover_blackout_utc: str = "20:55-23:05",
    ):
        self.enabled = enabled
        self.allowed_hours_utc = allowed_hours_utc
        self.rollover_blackout_utc = rollover_blackout_utc

    @staticmethod
    def _parse_time_range(range_str: str) -> tuple[int, int]:
        """Convert 'HH:MM-HH:MM' string to (start_minutes, end_minutes) from midnight."""
        try:
            start_s, end_s = range_str.split("-")
            sh, sm = map(int, start_s.split(":"))
            eh, em = map(int, end_s.split(":"))
            return sh * 60 + sm, eh * 60 + em
        except Exception as e:
            raise ValueError(f"Invalid time range format '{range_str}', expected 'HH:MM-HH:MM'") from e

    def is_trading_allowed(self, now_utc: datetime | None = None) -> tuple[bool, str]:
        """
        Returns (is_allowed, reason).
        """
        if not self.enabled:
            return True, "Session filter disabled"

        if now_utc is None:
            now_utc = datetime.now(timezone.utc)

        current_mins = now_utc.hour * 60 + now_utc.minute

        # 1. Check Rollover Blackout Window (20:55 - 23:05 UTC)
        try:
            rb_start, rb_end = self._parse_time_range(self.rollover_blackout_utc)
            if rb_start <= current_mins <= rb_end:
                return False, f"Rollover blackout active ({self.rollover_blackout_utc} UTC) — spread/swap surge"
        except ValueError:
            pass

        # 2. Check Allowed Trading Window (e.g. London & NY: 07:00 - 19:00 UTC)
        try:
            allowed_start, allowed_end = self._parse_time_range(self.allowed_hours_utc)
            if allowed_start <= allowed_end:
                if not (allowed_start <= current_mins <= allowed_end):
                    return False, f"Outside liquid trading hours ({self.allowed_hours_utc} UTC) — low volume/chop"
            else:
                # Overnight range (e.g. 22:00-06:00)
                if not (current_mins >= allowed_start or current_mins <= allowed_end):
                    return False, f"Outside liquid trading hours ({self.allowed_hours_utc} UTC) — low volume/chop"
        except ValueError:
            pass

        return True, "Trading session active"
