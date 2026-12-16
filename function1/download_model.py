"""首次配置时从作者仓库下载指定版本。大文件校验 SHA-256 后才启用。"""
from concurrent.futures import ThreadPoolExecutor
from time import time_ns
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "roberta-base-cold"
MODEL_ID = "thu-coai/roberta-base-cold"
REVISION = "614c097a485910d28beb75f60d90c61e3082b518"
WEIGHTS_SHA = "7a3dcc70ade1a65cf155f861e85ae9a9d4d61202265f12680662256142468866"
FILES = ("config.json", "vocab.txt", "special_tokens_map.json", "tokenizer_config.json", "README.md", "model.safetensors")


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def download_weights(url, destination):
    """分段下载权重并核对每段范围，防止网络代理截断大文件。"""
    size, step = 409104428, 8 * 1024 * 1024

    def fetch(start):
        end = min(start + step, size) - 1
        for attempt in range(3):
            try:
                with requests.get(url, params={"part": start, "t": time_ns()},
                                  headers={"Range": f"bytes={start}-{end}"}, timeout=(15, 75)) as r:
                    r.raise_for_status()
                    if r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}" or len(r.content) != end-start+1:
                        raise IOError("服务器返回的权重分段长度不符")
                    with destination.open("r+b") as output:
                        output.seek(start)
                        output.write(r.content)
                    return
            except (requests.RequestException, OSError):
                if attempt == 2:
                    raise

    with ThreadPoolExecutor(max_workers=5) as pool:
        for _ in pool.map(fetch, range(0, size, step)):
            pass


def download():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = MODEL_DIR / name
        if path.is_file() and path.stat().st_size and (name != FILES[-1] or digest(path) == WEIGHTS_SHA):
            continue
        print(f"正在下载 {name}", flush=True)
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            if name == FILES[-1]:
                download_weights(url, temporary)
            else:
                with requests.get(url, stream=True, timeout=(20, 120)) as response:
                    response.raise_for_status()
                    with temporary.open("wb") as stream:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
            if name == FILES[-1] and digest(temporary) != WEIGHTS_SHA:
                raise ValueError("权重校验失败，请重新运行配置。")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    download()
