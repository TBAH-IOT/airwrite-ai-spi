from __future__ import annotations


class GestureControls:
    """Dwell gestures are translated to the same recorder API as keyboard controls."""

    def __init__(self, config):
        self.c = config
        self.reset()

    def reset(self):
        self.needs_reset = True
        self.previous_gesture = None
        self.since = None
        self.previous_state = "READY"

    def observe(self, recorder, obs):
        if self.previous_state in ("DRAWING","PEN_UP") and recorder.state == "READY":
            self.needs_reset = True
        if obs.gesture != self.previous_gesture:
            self.previous_gesture,self.since = obs.gesture,obs.now
        held_ms = (obs.now-self.since)*1000
        if recorder.state in ("DRAWING","PEN_UP"):
            if obs.gesture == "DRAW": recorder.pen_down()
            else: recorder.pen_up()
        state_before = recorder.state
        recorder.observe(obs)
        if state_before in ("DRAWING","PEN_UP") and recorder.state == "READY":
            self.needs_reset = True
        if recorder.state == "READY":
            if self.needs_reset:
                if obs.gesture == "OPEN" and held_ms >= self.c["reset_hold_ms"]:
                    self.needs_reset = False
                    recorder.message = "Ready: hold index finger at the start point"
            elif obs.gesture == "DRAW" and held_ms >= self.c["start_hold_ms"]:
                recorder.start(obs.now)
        elif recorder.state in ("DRAWING","PEN_UP"):
            if obs.gesture == "FINISH" and held_ms >= self.c["finish_hold_ms"]:
                if recorder.finish(obs.now) is not None:
                    self.needs_reset = True
        self.previous_state = recorder.state
