"""下载函数四所需的中文 RoBERTa 权重和词表，并校验作者仓库的 SHA-256。"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns

import requests

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "roberta-base-cold"
REPO = "thu-coai/roberta-base-cold"
REV = "614c097a485910d28beb75f60d90c61e3082b518"
FILES = {'config.json': (898, '70893df95c0270ba971b62967257ee46ecb9e049122cbdaa9d33b86a1049f7e2'), 'model.safetensors': (409104428, '7a3dcc70ade1a65cf155f861e85ae9a9d4d61202265f12680662256142468866'), 'README.md': (1433, '3594575ad7089ca9660d5490ecec7b098e9f626302adf52f8f29282f7af5979d'), 'special_tokens_map.json': (125, 'b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3'), 'tokenizer_config.json': (372, '2c809202c59d4f6a58ed3853e99f10495bc5d4e35d0f9bfd91d8ee3f697cd41e'), 'vocab.txt': (109540, '45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c')}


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
    print("RoBERTa 所需文件均已通过固定版本 SHA-256 校验。", flush=True)


if __name__ == "__main__":
    download()
