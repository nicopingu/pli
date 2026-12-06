from pli.server import access_log as A


def test_local_probes_are_not_written(monkeypatch):
    monkeypatch.delenv("PLI_LOG_PROBES", raising=False)
    for path in ("/health", "/v1/health", "/running", "/metrics", "/v1/models", "/upstream/qwen3.8-27b/health",
                 "/ui/api/activity", "/ui/api/state?x=1"):
        assert not A.wanted("127.0.0.1", (f"GET {path} HTTP/1.1", "200", "-")), path
    assert not A.wanted("127.0.0.1", ("GET /health HTTP/1.1", "401", "-"))


def test_everything_else_is_written(monkeypatch):
    monkeypatch.delenv("PLI_LOG_PROBES", raising=False)
    assert A.wanted("192.168.1.84", ("GET /health HTTP/1.1", "200", "-"))          # from the network
    assert A.wanted("127.0.0.1", ("POST /v1/chat/completions HTTP/1.1", "200", "-"))
    assert A.wanted("127.0.0.1", ("GET /ui HTTP/1.1", "200", "-"))
    assert A.wanted("127.0.0.1", ())
    monkeypatch.setenv("PLI_LOG_PROBES", "1")
    assert A.wanted("127.0.0.1", ("GET /health HTTP/1.1", "200", "-"))
