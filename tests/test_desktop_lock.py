from pathlib import Path

from battleboats.training import desktop_lock as dl
from battleboats.training.desktop_lock import LockMonitor, parse_dbus_bool, parse_locked_hint, pick_session


def test_parsers():
    assert parse_dbus_bool('method return time=1 sender=:1.5\n   boolean true\n') is True
    assert parse_dbus_bool('method return\n   boolean false') is False
    assert parse_dbus_bool(None) is None and parse_dbus_bool("Error x") is None
    assert parse_locked_hint("yes\n") is True and parse_locked_hint("no") is False
    assert parse_locked_hint(None) is None
    out = "c1 1000 nick - pts/1 active no -\nc2 1000 nick seat0 tty7 active no -\n3 1001 bob seat0 tty2 active no -\n"
    assert pick_session(out, "nick") == "c2"
    assert pick_session(out, "zed") is None


def test_priority_and_fallback(monkeypatch, tmp_path: Path):
    calls = []

    def fake_run(cmd, env=None, timeout=3.0):
        calls.append(cmd[0])
        if cmd[0] == "dbus-send":
            return "method return\n boolean true" if "org.cinnamon.ScreenSaver" in cmd[3] else None
        return None

    monkeypatch.setattr(dl, "_run", fake_run)
    ov = tmp_path / "LOCK_OVERRIDE"
    m = LockMonitor(override_file=ov, uid=1000, user="nick")
    assert m.poll() == (True, "dbus:org.cinnamon.ScreenSaver")
    ov.write_text("unlocked\n")
    assert m.poll() == (False, "override")
    ov.write_text("garbage")
    assert m.poll()[1].startswith("dbus")


def test_logind_then_unknown(monkeypatch):
    def fake_run(cmd, env=None, timeout=3.0):
        if cmd[:2] == ["loginctl", "list-sessions"]:
            return "c2 1000 nick seat0 tty7 active no -\n"
        if cmd[:2] == ["loginctl", "show-session"]:
            return "yes\n"
        return None

    monkeypatch.setattr(dl, "_run", fake_run)
    assert LockMonitor(uid=1000, user="nick").poll() == (True, "logind")
    monkeypatch.setattr(dl, "_run", lambda *a, **k: None)
    assert LockMonitor(uid=1000, user="nick").poll() == (False, "unknown")
