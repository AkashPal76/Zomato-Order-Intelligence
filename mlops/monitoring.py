from collections import deque
class Metrics:
 def __init__(self): self.total_predictions=0; self.total_errors=0; self.flags=deque(maxlen=100); self.latencies=[]
 def record(self,flag,latency_ms,error=False): self.total_predictions+=1; self.total_errors+=int(error); self.flags.append(int(flag)); self.latencies.append(float(latency_ms))
 def snapshot(self):
  import numpy as np
  return {'total_predictions':self.total_predictions,'total_errors':self.total_errors,'flag_share_last_100':sum(self.flags)/max(1,len(self.flags)),'p50_ms':float(np.percentile(self.latencies,50)) if self.latencies else 0,'p95_ms':float(np.percentile(self.latencies,95)) if self.latencies else 0,'p99_ms':float(np.percentile(self.latencies,99)) if self.latencies else 0}
