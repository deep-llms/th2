"""Select 512-token single-document windows without modifying restored data."""
from pathlib import Path
import hashlib
import numpy as np
import torch

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()

class Rows:
    def __init__(self, stem, length=512):
        self.ids=np.memmap(str(stem)+'.bin',mode='r',dtype='<u4').reshape(-1,length)
        self.starts=np.memmap(str(stem)+'.starts',mode='r',dtype='u1').reshape(-1,length)
        if self.ids.shape != self.starts.shape:raise ValueError('Boundary shape mismatch')
    def eligible(self):
        chunks=[]
        for i in range(0,len(self.ids),8192):
            a=self.starts[i:i+8192]
            chunks.append(np.flatnonzero(~a[:,1:].any(1))+i)
        return np.concatenate(chunks)
    def batch(self, ix, device):
        if np.any(self.starts[ix,1:]):raise ValueError('Cross-document row')
        return torch.as_tensor(np.array(self.ids[ix],dtype=np.int64),device=device)


class ConcatRows:
    """E2 followed by its continuation E2X (user, 1 Dec: 8x / 16x token runs). Global row ids: E2 rows keep their ids
    (0 .. len(E2) - 1) and E2X row i is len(E2) + i, so every E2 row pin (measurement, calibration, 4x training rows)
    is unchanged. batch() keeps the requested order and the single-document check of Rows."""
    def __init__(self, first, second):
        self.parts, self.offset = (first, second), len(first.ids)
        self.length = first.ids.shape[1]
        if second.ids.shape[1] != self.length:raise ValueError('Row length mismatch')
    def __len__(self):
        return self.offset + len(self.parts[1].ids)
    def eligible(self):
        return np.concatenate([self.parts[0].eligible(), self.parts[1].eligible() + self.offset])
    def batch(self, ix, device):
        ix = np.asarray(ix, dtype=np.int64)
        if ix.min() < 0 or ix.max() >= len(self):raise IndexError('Row id outside E2 + E2X')
        low = ix < self.offset
        out = np.empty((len(ix), self.length), dtype=np.int64)
        for part, mask, shift in ((self.parts[0], low, 0), (self.parts[1], ~low, self.offset)):
            if mask.any():
                sub = ix[mask] - shift
                if np.any(part.starts[sub,1:]):raise ValueError('Cross-document row')
                out[mask] = np.array(part.ids[sub], dtype=np.int64)
        return torch.as_tensor(out, device=device)
