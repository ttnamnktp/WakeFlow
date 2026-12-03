"""WakeFlow reasoner: signed-flow events -> independent repetition counts."""
from core.signal_event import SignalEvent
from reasoning.directional_flow.counter import DirectionalCycleCounter, DirectionalOptions


class DirectionalFlowReasoner:
    def __init__(self, *, exercise='squat', require_action=False,
                 confidence_threshold=0.75, stable_predictions=3,
                 action_max_age_s=1.0, options=None):
        if exercise not in ('squat', 'pushup'):
            raise ValueError('exercise must be squat or pushup')
        if stable_predictions < 1 or not 0 <= confidence_threshold <= 1:
            raise ValueError('Invalid classification gate settings')
        if action_max_age_s <= 0:
            raise ValueError('action_max_age_s must be positive')
        self.require_action = require_action
        self.confidence = confidence_threshold
        self.stable_predictions = stable_predictions
        self.action_max_age_s = action_max_age_s
        self.counters = {name: DirectionalCycleCounter(DirectionalOptions(**(options or {})))
                         for name in ('squat', 'pushup')}
        self.exercise = exercise
        self.candidate = None
        self.streak = 0
        self.action_at = None
        self.last_flow_at = None
        self.last_flow = None
        self.flow_epoch = None
        self.calibration_id = 0

    def process(self, context):
        now = context.packet.timestamp_s
        for event in context.feature_events:
            if event.topic != 'action.tsm':
                continue
            output = event.payload
            label = (output.predicted_class or '').lower().replace('-', '').replace(' ', '')
            good = (output.ready and output.probabilities is not None
                    and max(output.probabilities) >= self.confidence
                    and label in self.counters)
            if self.action_at is not None and event.timestamp_s - self.action_at > self.action_max_age_s:
                self.candidate, self.streak = None, 0
            self.action_at = event.timestamp_s
            if not good:
                self.candidate, self.streak = None, 0
            elif label == self.candidate:
                self.streak += 1
            else:
                self.candidate, self.streak = label, 1
        allowed = True
        if self.require_action:
            allowed = (self.action_at is not None
                       and 0 <= now - self.action_at <= self.action_max_age_s
                       and self.streak >= self.stable_predictions)
            if not allowed and self.action_at is not None and now - self.action_at > self.action_max_age_s:
                self.candidate, self.streak = None, 0
            if allowed and self.candidate != self.exercise:
                old = self.counters[self.exercise]
                # Reject an unfinished cycle before switching exercise identity.
                old.update(None, now, valid=False, allowed=False)
                self.exercise = self.candidate
                self.counters[self.exercise].reset()
        counter = self.counters[self.exercise]
        flow_events = [e for e in context.feature_events if e.topic == 'motion.directional']
        if flow_events:
            self.last_flow = flow_events[-1].payload
            self.last_flow_at = flow_events[-1].timestamp_s
            epoch = self.last_flow.get('epoch', 0)
            if self.flow_epoch is not None and epoch != self.flow_epoch:
                counter.update(None, now, valid=False, allowed=False)
                counter.reset()
            self.flow_epoch = epoch
            calibration_id = self.last_flow.get('calibration_id', 0)
            if calibration_id != self.calibration_id:
                self.calibration_id = calibration_id
                if allowed:
                    counter.arm()
            if self.last_flow.get('calibration_state') in ('pending', 'calibrating', 'failed'):
                counter.reset()
                counter.issue = (
                    self.last_flow.get("calibration_reason")
                    or self.last_flow["reason"]
                )
            else:
                counter.update(self.last_flow['speed'], self.last_flow_at,
                               valid=self.last_flow['valid'], allowed=allowed)
        elif self.last_flow_at is not None and now - self.last_flow_at > counter.options.max_gap_s:
            counter.update(None, now, valid=False, allowed=allowed)
        elif not allowed:
            counter.update(None, now, valid=False, allowed=False)
        payload = {
            'exercise': self.exercise, 'phase': counter.phase,
            'count': counter.count, 'attempts': counter.attempts,
            'still_s': counter.still_s, 'initial_still_s': counter.options.initial_still_s,
            'speed': counter.speed, 'gate_open': bool(allowed),
            'down_excursion': counter.down, 'up_excursion': counter.up,
            'issue': counter.issue, 'flow': self.last_flow,
            'last_result': counter.last_result,
            'counts_by_exercise': {name: c.count for name, c in self.counters.items()},
        }
        return [SignalEvent('decision.directional_count', context.packet.frame_id, now, payload)]
