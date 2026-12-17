"""Transient manual slideshow over an authored revision, with deterministic clock injection."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from functools import wraps
from time import monotonic

from . import spt_interactions as interactions
from .spt_timeline import active_until, sound_cues
from .spt_transitions import evaluate_transition
from .utils.spt_errors import ConflictError, ReferenceError, ValidationError


def _at_show_revision(method):
    @wraps(method)
    def checked(show, *args, **kwargs):
        with show.document._lock:
            if show.document.revision != show.revision:
                raise ConflictError("The presentation changed. Start the show again.")
            return method(show, *args, **kwargs)

    return checked


class SlideShow:
    def __init__(self, document, *, slide_id=None, reduced_motion=None, clock=monotonic):
        self.document = document
        self.revision = document.revision
        self.clock = clock
        self.reduced_motion = (
            document.playback_options["reduced_motion"]
            if reduced_motion is None
            else reduced_motion
        )
        self._slides = {s["id"]: s for s in document.query_slides(limit=None)}
        self._order = list(self._slides)
        self._music = document.music
        self._visits = 0
        self._variables = document.session_runtime_variables
        self._values = interactions.initial(self._variables)
        self._bindings = interactions.bindings(document._data)
        self._feedback = ""
        self._interaction_error = ""
        self._event_trace = deque(maxlen=128)
        self._event_number = 0
        self._automatic_by_slide = {
            slide["id"]: interactions.automatic_actions(
                document._data["elements"][eid] for eid in slide["object_ids"])
            for slide in document._data["slides"]
        }
        if slide_id is None:
            slide_id = next((s for s in self._order if not self._slides[s]["hidden"]), None)
            if slide_id is None:
                raise ValidationError("All slides are hidden. Select a slide to present from here.")
        self._history = deque(maxlen=1024)
        self.blank = False
        self.paused = False
        self.ended = False
        self.sequence = 0
        self._outgoing = None
        self._reverse = None
        from .spt_models import model_view
        self._model_configs = {e["id"]: model_view(e) for e in document._data["elements"].values() if model_view(e) is not None}
        self._model_views = {}
        self._dynamic_offset = 0.0
        self._dynamic_started = self.clock()
        self._enter(slide_id)

    def _enter(self, slide_id, elapsed=0.0, clicks=()):
        if slide_id not in self._slides:
            raise ReferenceError("slide does not exist")
        if self.ended:
            self._reset_dynamic_clock()
        self.slide_id = slide_id
        self._visits += 1
        self._slide = self.document.slide_details(slide_id, include_elements=False)
        self._clicks = list(clicks)
        self._cue_count = sum(
            t.get("trigger") == "on-click" and not t.get("muted")
            for t in self._slide["timeline"]["tracks"]
        )
        self._reset_clock(elapsed)
        self.ended = False
        # Restoring a historical visit does not replay its completed cues.
        self._completed_cue = len(self._clicks)
        self._automatic("slide_enter")

    def _automatic(self, event):
        actions = self._automatic_by_slide[self.slide_id]
        if not any(a["trigger"] == event for a in actions):
            return False
        status = "applied"
        try:
            self._values, self._feedback = interactions.dispatch(
                actions, self._variables, self._values, self._feedback, self._bindings, event)
        except ValidationError as exc:
            # Leave/enter and clock events are independent atomic batches.
            # Do not stop a show or expose private expression failures to viewers.
            self._interaction_error = str(exc)
            status = "rejected"
        self._trace_event(event, status)
        return True

    def _trace_event(self, event, status):
        self._event_number += 1
        self._event_trace.append({"number": self._event_number, "event": event,
                                  "slide": self.slide_id, "status": status})

    def _sync_cue(self):
        cue = len(self._clicks)
        if self.ended or self.paused or self.blank or cue <= self._completed_cue:
            return
        if not any(a["trigger"] == "cue_complete" for a in self._automatic_by_slide[self.slide_id]):
            self._completed_cue = cue
            return
        elapsed = self._elapsed()
        if elapsed >= active_until(self._slide["timeline"], elapsed, self._clicks, self.reduced_motion):
            self._completed_cue = cue
            if self._automatic("cue_complete"):
                self.sequence += 1

    def _reset_clock(self, elapsed):
        self._offset = elapsed
        self._started = self.clock()

    def _elapsed(self):
        return self._offset + (0 if self.paused else max(0.0, self.clock() - self._started))

    def _dynamic_elapsed(self):
        return self._dynamic_offset + (0 if self.paused or self.blank or self.ended else max(0.0, self.clock()-self._dynamic_started))

    def _reset_dynamic_clock(self):
        self._dynamic_offset = self._dynamic_elapsed()
        self._dynamic_started = self.clock()

    def _scene(self, elapsed):
        scene = self.document.compile_slide(
            self.slide_id,
            time_seconds=elapsed,
            event_history=self._clicks,
            reduced_motion=self.reduced_motion,
        )
        return interactions.bind_scene(scene, self._values) if self._bindings else scene

    def _visit(self, target):
        if target is not None and target not in self._slides:
            raise ReferenceError("slide does not exist")
        elapsed = self._elapsed()
        self._automatic("slide_leave")
        self._reverse = None
        self._history.append((self.slide_id, elapsed, tuple(self._clicks)))
        self._outgoing = (
            self._scene(elapsed) if target is not None and not self.reduced_motion else None
        )
        if target is None:
            self._reset_dynamic_clock()
            self.ended = True
        else:
            self._enter(target)

    def _restore_visit(self):
        """Return to the actual visit, including its elapsed time and click history."""
        if not self._history:
            raise ValidationError("There is no previous slide visit to return to.")
        spec = self._slide["transition"]
        reverse = not self.ended and not self.reduced_motion and spec["kind"] == "morph"
        elapsed = self._elapsed()
        remaining = max(0., spec["duration"] - elapsed) if reverse and self._outgoing else 0.
        if not self.ended:
            self._automatic("slide_leave")
        self._outgoing = self._scene(elapsed) if reverse else None
        self._reverse = None
        self._enter(*self._history.pop())
        if reverse:
            self._reverse = (spec, self._offset - remaining)

    @_at_show_revision
    def control(self, action, *, target=None, expected_sequence=None):
        self._sync_cue()
        if expected_sequence is not None and expected_sequence != self.sequence:
            raise ConflictError("Show position changed. Try again.")
        if action == "blank":
            self._reset_dynamic_clock()
            self.blank = not self.blank
        elif action == "pause":
            self._reset_dynamic_clock()
            self._reset_clock(self._elapsed())
            self.paused = not self.paused
        elif action == "back":
            self._reverse = None
            if not self.ended and self._clicks:
                self._reset_clock(self._clicks.pop()["time"])
                self._completed_cue = len(self._clicks)
                self._outgoing = None
            elif self._history:
                self._restore_visit()
        elif self.ended:
            return
        elif action == "next":
            if len(self._clicks) < self._cue_count:
                self._clicks.append({"kind": "click", "time": self._elapsed()})
            else:
                remaining = self._order[self._order.index(self.slide_id) + 1 :]
                self._visit(next((s for s in remaining if not self._slides[s]["hidden"]), None))
        elif action == "jump":
            if target not in self._slides:
                raise ReferenceError("slide does not exist")
            self._visit(target)
        elif action == "model_view":
            from .spt_models import camera_change
            if not isinstance(target, dict) or not isinstance(target.get("id"), str):
                raise ValidationError("Choose a visible 3D model.")
            eid = target["id"]
            config = self._model_configs.get(eid)
            shown = next((c for c in self._scene(self._elapsed())["commands"] if c["id"] == eid and c["style"].get("opacity",1) > 0), None)
            if self.blank or config is None or shown is None:
                raise ValidationError("Choose a visible 3D model.")
            old = self._model_views.get(eid, {k:config[k] for k in ("yaw","pitch","zoom")})
            self._model_views[eid] = camera_change(config, old, target)
        elif action == "activate":
            commands = self._scene(self._elapsed())["commands"]
            hit = next((c for c in commands if c["id"] == target and "action" in c), None)
            if self.blank or hit is None or hit["style"].get("opacity", 1) == 0 or hit.get("superimposed", {}).get("mode") == "click_through":
                raise ValidationError("This object has no visible slide link.")
            if interactions.is_sequence(hit["action"]):
                if hit["action"]["trigger"] != "activate":
                    raise ValidationError("This interaction runs automatically, not on activation.")
                values, feedback, terminal = interactions.plan(
                    hit["action"], self._variables, self._values, self._feedback, self._bindings,
                    can_return=bool(self._history), can_cue=len(self._clicks) < self._cue_count)
                actions = self._automatic_by_slide[self.slide_id]
                watched = any(a["trigger"] == "variable_change" and
                              values[a["watch"]] != self._values[a["watch"]] for a in actions)
                try:
                    values, feedback = interactions.dispatch(
                        actions, self._variables, values, feedback, self._bindings,
                        "variable_change", before=self._values)
                except ValidationError:
                    if watched:
                        self._trace_event("variable_change", "rejected")
                    raise
                if watched:
                    self._trace_event("variable_change", "applied")
                # Publish before leave/enter so they see the committed action values.
                self._values, self._feedback = values, feedback
                if terminal:
                    if terminal["op"] == "navigate":
                        self._visit(terminal["slide_id"])
                    elif terminal["op"] == "return":
                        self._restore_visit()
                    else:
                        self._clicks.append({"kind": "click", "time": self._elapsed()})
            elif hit["action"].get("kind") == "return":
                self._restore_visit()
            else:
                self._visit(hit["action"]["slide_id"])
        else:
            raise ValidationError("unknown show control")
        self._sync_cue()
        self.sequence += 1

    def _sounds(self, elapsed):
        """What has started on this slide. A window plays each `key` once, and only while it is still fresh."""
        sound = self._slide["transition"].get("sound")
        started = [("arrive", sound, 0.0)] if sound else []
        started += sound_cues(self._slide["timeline"], elapsed, self._clicks, self.reduced_motion)
        return [{"key": f"{self._visits}:{key}:{start:.3f}", "asset_id": s["asset_id"], "volume": s["volume"],
                 "age": round(elapsed - start, 3)} for key, s, start in started]

    @_at_show_revision
    def frame(self, *, presenter=False, since=None):
        self._sync_cue()
        elapsed = self._elapsed()
        spec, start = self._reverse or (self._slide["transition"], 0)
        transition = evaluate_transition(spec, max(0., elapsed-start)) if self._outgoing else None
        completed = bool(transition and transition["progress"] >= 1)
        if completed:
            self._outgoing = self._reverse = transition = None
        moving = not (self.paused or self.blank or self.ended) and (
            transition is not None
            or elapsed
            < active_until(self._slide["timeline"], elapsed, self._clicks, self.reduced_motion)
        )
        result = {
            "sequence": self.sequence,
            "moving": moving,
            **({"dynamic_time": self._dynamic_elapsed(), "slide_time": elapsed,
                "model_views": deepcopy(self._model_views), "reduced_motion": self.reduced_motion} if self._model_configs else {}),
            "slide_id": self.slide_id,
            "blank": self.blank,
            "ended": self.ended,
            "paused": self.paused,
            **({"feedback": self._feedback} if self._feedback and not self.blank and not self.ended else {}),
            "music": None if self.ended else self._music,
            "sounds": [] if self.blank or self.ended else self._sounds(elapsed),
        }
        if since != self.sequence or moving or completed:
            result["scene"] = None if self.blank or self.ended else self._scene(elapsed)
            if result["scene"] and transition:
                if spec["kind"] == "morph":
                    from .spt_morph_routes import morph_scene
                    a, b, u = self._outgoing, result["scene"], transition["progress"]
                    if self._reverse:
                        a, b, u = b, a, 1-u
                    layers = [c for c in result["scene"]["commands"] if c.get("superimposed")]
                    result["scene"] = morph_scene(a, b, spec.get("morph", {}), u)
                    result["scene"]["commands"] = [c for c in result["scene"]["commands"] if not c.get("superimposed")] + layers
                else:
                    result.update(transition=transition, outgoing=self._outgoing)
        if presenter:
            result.update(
                **({"interaction_error": self._interaction_error} if self._interaction_error else {}),
                **({"automatic_trace": [dict(item) for item in self._event_trace]} if self._event_trace else {}),
                **({"session_values": dict(self._values),
                    "session_names": {v["id"]: v["name"] for v in self._variables}} if self._variables else {}),
                title=self._slide["title"],
                notes=deepcopy(self._slide["notes"]),
                cue=len(self._clicks),
                cue_count=self._cue_count,
                number=self._order.index(self.slide_id) + 1,
                total=len(self._order),
            )
        return result
