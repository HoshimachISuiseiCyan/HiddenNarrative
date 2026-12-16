"""训练、复核和测试共用缓存键。仅当正文序列与底座版本都吻合时复用。"""
from hashlib import sha256

import numpy as np
from download_model import REV, ROOT

FEATURE = REV + "-mean-cls-window256-v1"


def cache_path(texts):
    tag = sha256(FEATURE.encode())
    for line in texts:
        data = line.encode()
        tag.update(len(data).to_bytes(8, "big") + data)
    return ROOT / "cache" / (tag.hexdigest() + ".npy")


class CachedEncoder:
    """浏览和重训优先读取本地向量，新帖或材料变动才启动深度模型。"""
    def __init__(self, loader):
        self.load = loader
        self.device = "本地缓存或自动设备"

    def encode(self, texts, cache=False):
        if cache:
            path = cache_path(texts)
            if path.exists():
                return np.load(path, mmap_mode="r", allow_pickle=False)
        return self.load().encode(texts, cache=cache)
