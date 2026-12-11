"""The uptime probe: wakes the sleeping free service, then insists it is really serving."""

from deploy.probe import probe

HEALTHY = {"status": "ok", "chunks": 1193, "retrieval": "dense"}
LOADING = {"status": "ok", "chunks": 1193, "retrieval": "bm25", "dense": "loading", "reason": "embedding model loading"}
OFF = {**LOADING, "dense": "off", "reason": "collection fastapi-x not found"}


def run(*replies, page=200, tries=5):
    queue, now, waits = list(replies), [0.0], []

    def health(url):
        reply = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    def sleep(seconds):
        waits.append(seconds)
        now[0] += seconds

    result = probe("https://api.example", "https://site.example", health=health, page=lambda url: page, tries=tries,
                   sleep=sleep, clock=lambda: now[0])
    return result, waits


def test_a_healthy_service_passes_at_once():
    (ok, message), waits = run(HEALTHY)
    assert ok and waits == [] and "dense" in message


def test_a_cold_start_and_a_loading_model_are_waited_for():
    (ok, message), waits = run(OSError("timed out"), LOADING, HEALTHY)
    assert ok and len(waits) == 2 and "30 s" in message


def test_staying_on_the_fallback_fails_and_says_why():
    (ok, message), waits = run(OFF)
    assert not ok and "collection fastapi-x not found" in message and len(waits) == 4


def test_an_unreachable_service_fails_with_the_error_type_only():
    (ok, message), _ = run(OSError("secret detail"))
    assert not ok and "OSError" in message and "secret detail" not in message


def test_a_broken_site_page_fails_even_with_a_healthy_backend():
    (ok, message), _ = run(HEALTHY, page=500)
    assert not ok and "500" in message


def test_an_answer_without_documents_is_not_healthy():
    (ok, _), _ = run({"status": "ok", "chunks": 0, "retrieval": "dense"})
    assert not ok


def test_a_hanging_backend_is_given_up_in_time_to_report_it():
    now, calls = [0.0], []

    def health(url):
        calls.append(url)
        now[0] += 60  # every call hangs until its timeout
        raise TimeoutError

    ok, message = probe("https://api.example", "https://site.example", health=health, page=lambda url: 200,
                        sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0])
    assert not ok and "TimeoutError" in message
    assert len(calls) < 6 and now[0] <= 360  # well inside the job's ten minutes
