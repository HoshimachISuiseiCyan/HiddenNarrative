"""本地冻结 RoBERTa 编码器；推理只读取正文。"""
from feature_cache import cache_path, FEATURE
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import numpy as np
import torch
from transformers import BertModel, BertTokenizerFast

from download_model import MODEL


class Encoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.tok = BertTokenizerFast.from_pretrained(MODEL, local_files_only=True)
        self.net = BertModel.from_pretrained(MODEL, add_pooling_layer=False, local_files_only=True)
        self.net.to(self.device, dtype=torch.float16 if self.device=="cuda" else torch.float32).eval()
        self.net.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, texts, cache=False):
        if cache:
            path = cache_path(texts)
            if path.is_file():
                return np.load(path, allow_pickle=False)
        out = np.zeros((len(texts),1536), dtype="float32")
        order = sorted(range(len(texts)), key=lambda j:len(texts[j]))
        size = 24 if self.device=="cuda" else 8
        for start in range(0,len(order),size):
            idx = order[start:start+size]
            batch = self.tok([texts[j] for j in idx], padding=True, truncation=True, max_length=256,
                             return_tensors="pt", return_special_tokens_mask=True, return_overflowing_tokens=True)
            owners = batch.pop("overflow_to_sample_mapping").tolist()
            special = batch.pop("special_tokens_mask")
            total = np.zeros(len(idx))
            for a in range(0,len(owners),size):
                sl = slice(a,a+size)
                inputs = {k:v[sl].to(self.device) for k,v in batch.items()}
                h = self.net(**inputs).last_hidden_state.float()
                mask = inputs["attention_mask"].bool() & ~special[sl].to(self.device).bool()
                counts = mask.sum(1).clamp(min=1)
                means = (h*mask[:,:,None]).sum(1)/counts[:,None]
                vec = torch.cat([h[:,0], means],dim=1).cpu().numpy()
                for j,n in enumerate(counts.cpu().tolist()):
                    owner = owners[a+j]
                    out[idx[owner]] += vec[j]*n
                    total[owner] += n
            out[idx] /= total[:,None]
        if cache:
            path.parent.mkdir(exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                staged = Path(f.name)
                np.save(f,out)
            try:
                os.replace(staged,path)
            finally:
                staged.unlink(missing_ok=True)
        return out
