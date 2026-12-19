"""Live view of the substrate (§14-adjacent, but not the voice layer).

**This component observes and never participates.** It reads objects the
orchestrator already holds, through the read-only accessors on `Orchestrator`,
and calls nothing that computes a system quantity for the system's own use. The
one method it calls rather than reads — `SevenDS.assess` — is a pure read of the
delta log and assigns nothing to instance state.

**Why a thread and a socket rather than a file or a callback.** A callback would
mean editing the turn path, and the turn path is where every decision lives. A
file would put I/O on that path; nothing in `nyrel/` writes during a turn today
and this should not be the first thing to. Polling an in-process object from a
GUI loop would put rendering on the same thread as a ~38s blocking model call.

So: the run owns one thread, the snapshot server another, and the browser is a
separate process entirely. The model call blocks on a socket and releases the
GIL, so serialising ~65 items a few times a second costs nothing against it, and
no animation cost can ever reach turn timing.

**The snapshot is built on demand from state that already exists.** Nothing here
is computed *for* the display during a turn.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nyrel import config
from nyrel.qc.convergence import check_convergence
from nyrel.runtime.machine import State

HERE = Path(__file__).resolve().parent

# Convergence is computed by `run_genesis` and `escalate_silence` and by nothing
# else. Rendering a live ratio during ACTIVE would put a criterion on screen that
# the system is not running — the same shape as a computed-but-never-read value,
# arriving through the display instead of the code.
CONVERGENCE_STATES = {State.GENESIS: config.CONVERGENCE_K_GENESIS,
                      State.SILENCE_WAITING: config.CONVERGENCE_K_SILENCE}


class Observer:
    """Builds a JSON snapshot of one orchestrator. Reads only."""

    def __init__(self, orchestrator):
        self._orc = orchestrator
        self.note = {"text": "", "at": 0.0, "seq": 0}   # last response, for the orb
        self.driver = "idle"
        # Counts /state requests served. This exists so a condition that claims a
        # live tab can be checked rather than asserted: a browser that failed to
        # open, or one the OS throttled to a stop, both look exactly like a tab
        # sitting there working, and the poll count is what separates them.
        # Incremented on the serving thread; never read by anything in nyrel/.
        self.polls = 0
        # Frames the page reports having drawn. A hidden tab keeps polling while
        # requestAnimationFrame never fires, so `polls` alone cannot distinguish
        # a rendering tab from a stopped one -- this can.
        self.frames = 0

    def response(self, text: str) -> None:
        """Called by the driver when the system has produced a response.

        The text is a *reaction cue* for the orb, not substrate content — it is
        already in the substrate by the time this runs, and this copy is written
        to the screen and nowhere else.
        """
        self.note = {"text": text, "at": time.time(), "seq": self.note["seq"] + 1}

    def snapshot(self) -> dict:
        orc = self._orc
        # One read of the tuple, not a lazy walk: items are frozen and appended,
        # so the worst case is seeing N where a turn is about to make it N+1.
        items = orc.substrate.items
        entries = orc.log.entries
        space = orc.conversational.space
        state = orc.state

        pad = lambda c: [c.pleasure, c.arousal, c.dominance]
        # Elapsed seconds from the first write, so the display's time axis is a
        # real interval rather than a write counter: density along it then means
        # how fast the instance was writing, which is a fact about the run.
        stamps = [it.timestamp for it in items] + [e.timestamp for e in entries]
        t0 = min(stamps) if stamps else time.time()

        # Regions carry MEMBER ITEM IDS, never a cluster identifier. Identifiers
        # are reassigned at every refit and mean nothing across one; the ids do.
        by_index = {i: it.sequence for i, it in enumerate(items)}
        regions, clustered = [], set()
        for c in space.clusters:
            members = sorted(by_index.get(i) for i in c.member_indices
                             if by_index.get(i) is not None)
            if not members:
                continue
            clustered.update(members)
            regions.append({
                "members": members,
                "core": sorted(by_index.get(i) for i in c.core_indices
                               if by_index.get(i) is not None),
                "emotion": pad(c.emotion) if c.emotion is not None else None,
            })
        unclustered = [it.sequence for it in items if it.sequence not in clustered]

        conv = {"evaluated": False, "state": state.value,
                "reason": "not evaluated in this state"}
        if state in CONVERGENCE_STATES and entries:
            k = CONVERGENCE_STATES[state]
            last = entries[-1]
            import numpy as np
            r = check_convergence(float(np.linalg.norm(last.raw)), orc.log, k)
            conv = {"evaluated": True, "state": state.value, "k": k,
                    "magnitude": r.magnitude, "baseline": r.baseline,
                    "threshold": r.threshold,
                    "ratio": None if r.ratio == float("inf") else r.ratio,
                    "low": bool(r.low)}

        reg = orc.guard.assess(orc.log)          # D-7DS: the whole substrate, every channel

        return {
            "t": time.time(),
            "driver": self.driver,
            "state": state.value,
            "pad": {"main": pad(orc.substrate.main_emotion),
                    "self_referential": pad(orc.substrate.self_referential_emotion),
                    "consolidation": pad(orc.consolidation.coordinate)},
            "delta": {
                "latest": entries[-1].magnitude if entries else 0.0,
                "history": [e.magnitude for e in entries[-96:]],
                "tags": [e.tag.value for e in entries[-96:]],
                "count": len(entries),
            },
            "items": [{"seq": it.sequence, "pad": pad(it.pad),
                       "w": it.self_referentiality, "origin": it.origin.value,
                       "amp": it.amplitude, "t": it.timestamp - t0,
                       "text": it.content} for it in items],
            # The coordinate path §13 measures drift over. Both sides are logged
            # (log.py stores them precisely so a trajectory exists); nothing has
            # displayed them until now, and the divergence between them is real.
            # `w` is the store's self-referentiality mean as it stood at that
            # entry -- the same 0-1 quantity radius carries everywhere else in
            # this view. It is null for entries recorded before the field
            # existed, and the display renders nothing for those rather than
            # placing them at a radius no measurement supports. The threads
            # previously sat at a hardcoded 0.5, which asserted a value the log
            # did not contain.
            "trajectory": [{"t": e.timestamp - t0, "tag": e.tag.value,
                            "m": e.magnitude,
                            "w": e.self_referentiality_mean,
                            "main": pad(e.main_emotion),
                            "self": pad(e.self_referential_emotion)}
                           for e in entries],
            "clusters": {"revision": space.revision, "refits": space.refit_count,
                         "eps": space.eps, "min_samples": space.min_samples,
                         "regions": regions, "unclustered": unclustered},
            "convergence": conv,
            # Watch-and-report (S5, 2026-10-20): whether the pull is on, and each channel's RAW
            # reading. Strength and ceiling pressure are not offered: with the ceilings withdrawn
            # (S2) they read 0 by construction, a value no measurement drives.
            "sevends": {"pull": config.SEVENDS_PULL,
                        "channels": {c.name: {"samples": c.samples,
                                              "persistence": c.persistence_beyond_wandering,
                                              "collapse": c.collapse, "layer1": c.layer1_raw,
                                              "swing": c.swing, "intensity": c.intensity,
                                              "reinforcement": c.reinforcement,
                                              "axis": c.reinforced_axis}
                                     for c in reg.channels},
                        "predictability": orc.cycle.predictability},
            "note": self.note,
        }


def serve(observer: Observer, port: int = 8737):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):            # keep the console for the run
            pass

        def do_GET(self):
            if self.path.startswith("/state"):
                observer.polls += 1
                _, _, query = self.path.partition("?")
                reported = parse_qs(query).get("f", ["0"])[0]
                if reported.isdigit():
                    observer.frames = max(observer.frames, int(reported))
                body = json.dumps(observer.snapshot()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = (HERE / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
