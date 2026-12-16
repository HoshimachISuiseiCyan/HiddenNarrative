"""对接官方 ChineseBERT。使用字、带声调拼音和预训练字形权重计算上下文表示。"""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pypinyin import Style, pinyin
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertConfig, BertModel, BertTokenizerFast

from download_model import MODEL, REV, ROOT

FEATURE_VERSION = "chinesebert-full12-cls-mean-v1-" + REV


@lru_cache(maxsize=1024)
def readings(text):
    """每个原文字符对应一个拼音，非汉字保留空位，避免 emoji 破坏位置对齐。"""
    return tuple(p[0] for p in pinyin(text, style=Style.TONE3, heteronym=True,
                                      errors=lambda chars: [[""] for _ in chars]))


class ChineseBert(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = BertConfig.from_json_file(str(MODEL / "config.json"))
        state = torch.load(MODEL / "pytorch_model.bin", weights_only=True, mmap=True, map_location="cpu")
        # 显式装入官方张量，包括训练好的字形表。严格核对全部编码层，不随机补权重。
        with torch.device("meta"):
            self.bert = BertModel(cfg, add_pooling_layer=False)
        self.bert.load_state_dict({k: state["bert." + k] for k in self.bert.state_dict()},
                                  assign=True, strict=True)
        self.bert.embeddings.position_ids = torch.arange(cfg.max_position_embeddings)[None, :]
        self.bert.embeddings.token_type_ids = torch.zeros_like(self.bert.embeddings.position_ids)
        prefix = "bert.embeddings."
        self.glyph = nn.Embedding.from_pretrained(state[prefix + "glyph_embeddings.embedding.weight"])
        self.sound = nn.Embedding.from_pretrained(state[prefix + "pinyin_embeddings.embedding.weight"])
        with torch.device("meta"):
            self.conv = nn.Conv1d(128, cfg.hidden_size, 2)
            self.glyph_map = nn.Linear(1728, cfg.hidden_size)
            self.fusion = nn.Linear(3 * cfg.hidden_size, cfg.hidden_size)
        for layer, name in [(self.conv, "pinyin_embeddings.conv"), (self.glyph_map, "glyph_map"),
                            (self.fusion, "map_fc")]:
            layer.load_state_dict({k: state[prefix + name + "." + k] for k in ("weight", "bias")},
                                  assign=True, strict=True)

    def forward(self, ids, sound_ids, mask):
        batch, length = ids.shape
        sound = self.sound(sound_ids).reshape(batch * length, 8, -1).transpose(1, 2)
        sound = self.conv(sound).amax(dim=-1).reshape(batch, length, -1)
        glyph = self.glyph_map(self.glyph(ids))
        word = self.bert.embeddings.word_embeddings(ids)
        fused = self.fusion(torch.cat((word, sound, glyph), dim=-1))
        # 标准 BERT 在这里添加位置和句段嵌入，再经过完整的 12 层编码器。
        return self.bert(inputs_embeds=fused, attention_mask=mask).last_hidden_state


class Encoder:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.tok = BertTokenizerFast(vocab_file=str(MODEL / "vocab.txt"), do_lower_case=True)
        self.sounds = json.loads((MODEL / "config" / "pinyin2tensor.json").read_text(encoding="utf-8"))
        self.alphabet = json.loads((MODEL / "config" / "pinyin_map.json").read_text(encoding="utf-8"))["char2idx"]
        self.model = ChineseBert().to(device=self.device, dtype=torch.float16 if self.device=="cuda"
                                      else torch.float32).requires_grad_(False).eval()

    @lru_cache(maxsize=4096)
    def sound_ids(self, syllable):
        if syllable in self.sounds:
            return self.sounds[syllable]
        if 0 < len(syllable) <= 8 and all(c in self.alphabet for c in syllable):
            return [self.alphabet[c] for c in syllable] + [0] * (8 - len(syllable))
        return [0] * 8

    @torch.inference_mode()
    def encode(self, texts, progress=None):
        """短帖按长度组成批次；较长帖子分窗后按有效词元数加权，覆盖全文。"""
        count = len(texts)
        vectors = np.zeros((count, 1536), dtype="float32")
        order = sorted(range(count), key=lambda i: len(texts[i]))
        size = 32 if self.device == "cuda" else 12
        for start in range(0, count, size):
            indices = order[start:start+size]
            group = [texts[i] for i in indices]
            batch = self.tok(group, return_tensors="pt", padding=True, truncation=True,
                             max_length=256, return_offsets_mapping=True, return_overflowing_tokens=True)
            sources = batch["overflow_to_sample_mapping"].tolist()
            sounds = [readings(t) for t in group]
            totals = np.zeros(len(group), dtype=np.int64)
            for i in range(0, len(sources), size):
                stop = min(i + size, len(sources))
                offsets = batch["offset_mapping"][i:stop].numpy()
                py = np.zeros((*offsets.shape[:2], 8), dtype=np.int64)
                for j, ranges in enumerate(offsets):
                    phonetic = sounds[sources[i+j]]
                    for k, (a, b) in enumerate(ranges):
                        if b == a + 1:
                            py[j, k] = self.sound_ids(phonetic[a])
                ids = batch["input_ids"][i:stop].to(self.device)
                mask = batch["attention_mask"][i:stop].to(self.device)
                hidden = self.model(ids, torch.from_numpy(py).to(self.device), mask)
                content = torch.as_tensor(offsets[:,:,1] > offsets[:,:,0], device=self.device)
                n = content.sum(1).clamp(min=1)
                # 只对正文求平均，排除填充和首尾特殊符号。
                means = (hidden.float() * content[:,:,None]).sum(1) / n[:,None]
                representation = torch.cat([hidden[:,0].float(), means], dim=-1).cpu().numpy()
                for j, weight in enumerate(n.cpu().tolist()):
                    local = sources[i+j]
                    vectors[indices[local]] += representation[j] * weight
                    totals[local] += weight
            vectors[indices] /= totals[:,None]
            if progress is not None:
                progress(min(start+size, count), count)
        return vectors

    def encoded_split(self, texts, progress=None):
        """只缓存正文向量。改正文、模型或向量算法后键自动改变，训练标签每次重读。"""
        tag = sha256(FEATURE_VERSION.encode())
        for text in texts:
            value = text.encode("utf-8")
            tag.update(len(value).to_bytes(8, "little"))
            tag.update(value)
        cache = ROOT / "cache"
        cache.mkdir(exist_ok=True)
        path = cache / (tag.hexdigest() + ".npy")
        if path.exists():
            return np.load(path, allow_pickle=False)
        values = self.encode(texts, progress)
        with NamedTemporaryFile(dir=cache, delete=False) as f:
            staged = Path(f.name)
            np.save(f, values, allow_pickle=False)
        try:
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
        return values
