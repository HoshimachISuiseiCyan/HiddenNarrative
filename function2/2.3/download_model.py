"""函数 2.3 的模型、llama.cpp 和 CUDA 运行库。仅在文件缺失时联网。"""
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile
import json
import requests

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
MODEL = ROOT / "models" / "Qwen3.5-4B-Q5_K_M.gguf"
MODEL_SHA = "8814232b85594dcd46c50e5b8b29324a7efe9e746edbe8a3d1df3d3fce7aad39"
REPO = "unsloth/Qwen3.5-4B-GGUF"
REVISION = "e87f176479d0855a907a41277aca2f8ee7a09523"
BUILD = "b13304"
RUNTIME = ROOT / "runtime" / BUILD
SERVER = RUNTIME / "llama-server.exe"
PACKAGES = {
    "llama": (f"llama-{BUILD}-bin-win-cuda-12.4-x64.zip",
              "5d35bc5d631b88859768ae503b15653533b0c1d65236a76dd5cfe05e9b150ef0"),
    "cuda": ("cudart-llama-bin-win-cuda-12.4-x64.zip",
             "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def fetch(path, sha, urls):
    if path.is_file() and digest(path) == sha:
        return
    part = path.with_suffix(path.suffix + ".part")
    for url in urls:
        if part.is_file() and digest(part) == sha:
            part.replace(path)
            return
        print("下载", path.name, flush=True)
        try:
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with requests.get(url, headers=headers, stream=True, timeout=(15, 100)) as r:
                if r.status_code == 416:
                    part.unlink(missing_ok=True)
                r.raise_for_status()
                with part.open("ab" if r.status_code == 206 else "wb") as out:
                    for block in r.iter_content(1024 * 1024):
                        out.write(block)
        except requests.RequestException as exc:
            print(f"{path.name} 下载中断，{type(exc).__name__}")
            continue
        if digest(part) == sha:
            part.replace(path)
            return
        part.unlink()
    raise RuntimeError(f"{path.name} 下载或 SHA-256 核验失败，请检查网络和磁盘后重新启动。")


def install_runtime():
    RUNTIME.mkdir(parents=True, exist_ok=True)
    for key, (name, sha) in PACKAGES.items():
        manifest = RUNTIME / (key + ".json")
        if manifest.is_file():
            hashes = json.loads(manifest.read_text(encoding="utf-8"))
            if hashes and all((RUNTIME / k).is_file() and digest(RUNTIME / k) == v for k,v in hashes.items()):
                continue
        archive = CACHE / (key + ".zip")
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}"
        fetch(archive, sha, [url, url])
        hashes = {}
        with ZipFile(archive) as files:
            for item in files.infolist():
                leaf = Path(item.filename).name
                if not (leaf.lower().endswith(".dll") or leaf == SERVER.name or "license" in leaf.lower()):
                    continue
                target = RUNTIME / leaf
                with files.open(item) as src, target.open("wb") as dst:
                    copyfileobj(src, dst, 1024 * 1024)
                hashes[leaf] = digest(target)
        manifest.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
        archive.unlink()
    if not SERVER.is_file():
        raise RuntimeError("缺少 llama-server.exe，请检查运行库。")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    install_runtime()
    fetch(MODEL, MODEL_SHA, [
        f"https://www.modelscope.cn/models/{REPO}/resolve/master/{MODEL.name}",
        f"https://huggingface.co/{REPO}/resolve/{REVISION}/{MODEL.name}",
    ])
    print("函数 2.3 · Qwen3.5-4B Q5_K_M 和本地运行库已校验。")
