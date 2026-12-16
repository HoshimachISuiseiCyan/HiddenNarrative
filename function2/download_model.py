"""下载函数二所需的 ChineseBERT 权重、词表和拼音映射，并校验作者仓库的 SHA-256。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns

import requests

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "ChineseBERT-base"
REPO = "ShannonAI/ChineseBERT-base"
REV = "aa8b6fa9c3427f77b0911b07ab35f2b1b8bf248b"
FILES = {
    "config.json": (687, "c014e9694a4a9bf2ffdade6a16466c6220bcb0989bf23123ce759aed27fdded8"),
    "vocab.txt": (117890, "8de924e32def1a85879c4e153d4ebee505d96702c477db4b712698971f7b3698"),
    "config/pinyin_map.json": (466, "4e2181bd903d58c876b12f1942ba535b8a329ecc93d916ed946a5132e9aaab4e"),
    "config/pinyin2tensor.json": (50573, "38083adb20dd4d21f39e3cd8f048f5237e39e0dc35e482229854b8bba3419d52"),
    "pytorch_model.bin": (591904556, "ef723c532668d328523cd663ea5eefec1c2eaf8e118458f086bc357115e0aad9"),
}


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def download_file(name, destination, size, checksum):
    # 支持指定可用的镜像。网络不通时换线路，保存前仍与官方摘要比对。
    sites = list(dict.fromkeys([os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/"),
                                "https://huggingface.co"]))
    step = 8 * 1024 * 1024
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.truncate(size)

    def block(start):
        last = min(start + step, size) - 1
        headers = {"Range": f"bytes={start}-{last}"} if size > step else {}
        last_error = None
        for use_proxy in (False, True):
            for site in sites:
                try:
                    with requests.Session() as session:
                        session.trust_env = use_proxy
                        url = f"{site}/{REPO}/resolve/{REV}/{name}"
                        with session.get(url, params={"download": "true", "part": start, "t": time_ns()},
                                         headers=headers, stream=True, timeout=(12, 90)) as resp:
                            resp.raise_for_status()
                            if headers and resp.headers.get("Content-Range") != f"bytes {start}-{last}/{size}":
                                raise OSError("下载端没有返回请求的字节段")
                            length = 0
                            with temp.open("r+b") as out:
                                out.seek(start)
                                for chunk in resp.iter_content(256 * 1024):
                                    length += len(chunk)
                                    if length > last - start + 1:
                                        raise OSError("文件长度超出请求范围")
                                    out.write(chunk)
                            if length != last - start + 1:
                                raise OSError("下载未完成")
                            return
                except (OSError, requests.RequestException) as exc:
                    last_error = exc
        raise RuntimeError(f"{name} 下载失败，起始位置 {start}") from last_error

    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for _ in pool.map(block, range(0, size, step)):
                pass
        if sha256(temp) != checksum:
            raise ValueError(f"{name} 官方权重校验失败")
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def download():
    for name, (size, checksum) in FILES.items():
        dest = MODEL / name
        if dest.is_file() and dest.stat().st_size == size and sha256(dest) == checksum:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"正在下载 {name}", flush=True)
        download_file(name, dest, size, checksum)
    print("ChineseBERT 所需文件均已通过官方 SHA-256 校验。", flush=True)


if __name__ == "__main__":
    download()
