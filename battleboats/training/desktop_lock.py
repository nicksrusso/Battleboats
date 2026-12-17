"""Is the desktop locked? Used to give background training more CPU only while
nobody is at the PC.

Sources, first answer wins (Nick's PC runs Cinnamon on X11):

1. Override file (``LOCK_OVERRIDE`` in the run dir) containing ``locked`` or
   ``unlocked``, for testing and manual control.
2. The screensaver's D-Bus ``GetActive`` on the user's session bus
   (org.cinnamon.ScreenSaver, then org.gnome.ScreenSaver,
   org.freedesktop.ScreenSaver). ``true`` while the lock screen is up.
3. systemd-logind ``LockedHint`` of the user's active graphical session
   (``loginctl show-session``).

If nothing answers, the desktop counts as unlocked, so the trainer stays at
its small "active" footprint.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple

SCREENSAVERS = ("org.cinnamon.ScreenSaver", "org.gnome.ScreenSaver", "org.freedesktop.ScreenSaver")


def _run(cmd: List[str], env=None, timeout: float = 3.0) -> Optional[str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout if p.returncode == 0 else None


def parse_dbus_bool(out: Optional[str]) -> Optional[bool]:
    """'method return ...\\n   boolean true' -> True."""
    if not out:
        return None
    for tok in reversed(out.split()):
        if tok in ("true", "false"):
            return tok == "true"
    return None


def parse_locked_hint(out: Optional[str]) -> Optional[bool]:
    if out is None:
        return None
    v = out.strip().lower()
    return {"yes": True, "no": False}.get(v)


def pick_session(list_out: Optional[str], user: str) -> Optional[str]:
    """First seat session of ``user`` from 'loginctl list-sessions --no-legend'."""
    if not list_out:
        return None
    rows = [line.split() for line in list_out.splitlines() if line.strip()]
    mine = [r for r in rows if len(r) >= 3 and r[2] == user]
    seated = [r for r in mine if len(r) >= 4 and r[3].startswith("seat")]
    best = seated or mine
    return best[0][0] if best else None


class LockMonitor:
    def __init__(self, override_file: Optional[Path] = None, uid: Optional[int] = None,
                 user: Optional[str] = None) -> None:
        self.override_file = Path(override_file) if override_file else None
        self.uid = os.getuid() if uid is None else uid
        self.user = user or os.environ.get("USER") or os.environ.get("LOGNAME") or ""
        self.env = dict(os.environ)
        self.env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{self.uid}/bus")

    def _override(self) -> Optional[bool]:
        if self.override_file is None or not self.override_file.is_file():
            return None
        v = self.override_file.read_text().strip().lower()
        return {"locked": True, "unlocked": False}.get(v)

    def _dbus(self) -> Tuple[Optional[bool], str]:
        for name in SCREENSAVERS:
            path = "/" + name.replace(".", "/")
            out = _run(["dbus-send", "--session", "--print-reply", f"--dest={name}", path, f"{name}.GetActive"],
                       env=self.env)
            v = parse_dbus_bool(out)
            if v is not None:
                return v, name
        return None, ""

    def _logind(self) -> Optional[bool]:
        sid = pick_session(_run(["loginctl", "list-sessions", "--no-legend"]), self.user)
        if not sid:
            return None
        return parse_locked_hint(_run(["loginctl", "show-session", sid, "-p", "LockedHint", "--value"]))

    def poll(self) -> Tuple[bool, str]:
        """(locked, source). Unknown counts as unlocked."""
        v = self._override()
        if v is not None:
            return v, "override"
        v, name = self._dbus()
        if v is not None:
            return v, f"dbus:{name}"
        v = self._logind()
        if v is not None:
            return v, "logind"
        return False, "unknown"


if __name__ == "__main__":
    print(LockMonitor().poll())
