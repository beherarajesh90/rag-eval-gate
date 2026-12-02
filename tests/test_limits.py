from backend.limits import DailyCap, SlidingWindowLimiter


class Clock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def test_sliding_window_blocks_after_max_and_recovers_with_clock():
    clock = Clock()
    limiter = SlidingWindowLimiter(max_events=2, window_seconds=60, clock=clock)
    assert limiter.allow("ip1")
    assert limiter.allow("ip1")
    assert not limiter.allow("ip1")
    assert limiter.allow("ip2")  # keys are independent
    clock.t = 61
    assert limiter.allow("ip1")


def test_sliding_window_blocked_attempts_do_not_extend_the_window():
    clock = Clock()
    limiter = SlidingWindowLimiter(max_events=1, window_seconds=60, clock=clock)
    assert limiter.allow("ip")
    clock.t = 30
    assert not limiter.allow("ip")
    clock.t = 61
    assert limiter.allow("ip")


def test_daily_cap_blocks_after_limit_and_resets_next_utc_day():
    clock = Clock(86400 * 100 + 10)  # some UTC day, just after midnight
    cap = DailyCap(limit=2, clock=clock)
    assert cap.take()
    assert cap.take()
    assert not cap.take()
    clock.t = 86400 * 101 + 1  # next UTC day
    assert cap.take()
