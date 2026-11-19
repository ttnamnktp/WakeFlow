from core.signal_event import SignalEvent
from core.reasoning_interface import ReasoningContext


class ReasoningPipeline:

    def __init__(self, modules, store):
        self.modules = list(modules)
        self.store = store

    def process_frame(self, packet, feature_events):

        context = ReasoningContext(
            packet=packet,
            feature_events=tuple(feature_events),
            store=self.store,
        )

        emitted = []

        for name, module in self.modules:

            events = module.process(context)

            for event in events:

                if not isinstance(event, SignalEvent):
                    raise TypeError(
                        f"{name} must emit SignalEvent"
                    )

                if (
                    event.frame_id != packet.frame_id
                    or abs(event.timestamp_s - packet.timestamp_s) > 1e-8
                ):
                    raise ValueError(
                        f"{name}: event frame/timestamp mismatch"
                    )

                self.store.add(event)
                emitted.append(event)

        return emitted