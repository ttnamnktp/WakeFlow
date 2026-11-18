"""
FrameManager:
- Decide to feed what frame to backend module
- 
Time-based sampling. No model inference occurs here.

"""
from core.data_types import FramePacket

class FrameManager:
    def __init__(self, tsm_target_fps: float = 8.0):
        if tsm_target_fps <= 0:
            raise ValueError('tsm_target_fps must be positive')
        self.tsm_target_fps = float(tsm_target_fps)
        self.interval_s = 1.0 / self.tsm_target_fps
        self.next_tsm_s = None

    def should_run_tsm(self, packet: FramePacket) -> bool:
        
        t = packet.timestamp_s

        if self.next_tsm_s is None: # Initialize next_tsm_s
            self.next_tsm_s = t

        if t + 1e-9 < self.next_tsm_s:  # Skip missed slots rather than running several times on one frame.
            return False
        
        while self.next_tsm_s <= t + 1e-9: # Update next time step to run tsm
            self.next_tsm_s += self.interval_s
        return True

    def reset(self):
        self.next_tsm_s = None
