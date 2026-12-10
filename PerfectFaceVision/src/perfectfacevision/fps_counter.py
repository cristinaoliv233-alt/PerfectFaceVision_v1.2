import time

class FPSCounter:
    def __init__(self,smoothing=0.9):
        self.smoothing=smoothing
        self.previous=time.perf_counter()
        self.fps=0.0
    def update(self):
        now=time.perf_counter(); delta=now-self.previous; self.previous=now
        if delta>0:
            instant=1.0/delta
            self.fps=instant if self.fps==0 else self.smoothing*self.fps+(1-self.smoothing)*instant
        return self.fps
