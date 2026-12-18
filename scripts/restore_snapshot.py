"""Download and restore the encrypted HiddenNarrative release to a NEW directory.
No key material is sent to GitHub. Requires Python 3.11+, age 1.4+ and tar with zstd.
"""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request

SNAPSHOT = "20261217"
SOURCE = f"https://github.com/HoshimachISuiseiCyan/HiddenNarrative/releases/download/snapshot-{SNAPSHOT}/"
SUMS = "SHA256SUMS.txt"
MANIFEST_HASH = "f1eb33c5f022859a2eded8d180ac2aabdf24d98c6195e0cad048458cdc86cd32"
PREFIX = f"HiddenNarrative-{SNAPSHOT}.tar.zst.age."
AGE_EXE_HASH = "9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7"
HERE = Path(__file__).resolve().parent
LOCAL = Path.home() / ".hidden-narrative-keys"
KEY_NAME = "HiddenNarrative-20261217.agekey"

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def obtain(root, name, sha, offline, direct=False):
    path = root / name
    if path.is_file() and digest(path) == sha:
        return path
    if offline:
        raise ValueError(f"本地文件缺失或校验错误 {name}")
    stage = root / (name + ".partial")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if direct else urllib.request.build_opener()
    for attempt in range(5):
        try:
            request = urllib.request.Request(SOURCE + name, headers={"User-Agent":"HiddenNarrative-Restore"})
            with opener.open(request,timeout=180) as response, stage.open('wb') as f:
                shutil.copyfileobj(response, f, length=1024**2)
            if digest(stage) != sha:
                raise ValueError("SHA-256 mismatch " + name)
            stage.replace(path)
            return path
        except (OSError,ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise RuntimeError(name)

def read_manifest(path):
    rows = []
    for line in path.read_text('ascii').splitlines():
        sha, name = line.split('  ', 1)
        if name != PREFIX + str(len(rows)+1).zfill(3) or len(sha) != 64:
            raise ValueError("分卷清单的顺序或校验值错误")
        rows.append((name, sha))
    if not rows:
        raise ValueError("没有找到分卷")
    return rows

def select_age(provided):
    if provided:
        return str(provided.resolve(strict=True))
    for exe in (LOCAL / 'age.exe', HERE / 'age.exe'):
        if os.name == 'nt' and exe.is_file() and digest(exe) == AGE_EXE_HASH:
            return str(exe)
    raise ValueError("请用 --age 指定可信的 age 1.4 或更新版本程序路径")

def unpack(paths, key, age, dest):
    tar = str(Path(os.environ['SystemRoot'])/'System32'/'tar.exe') if os.name == 'nt' else shutil.which('tar')
    if not tar or not Path(tar).is_file():
        raise ValueError("未找到 tar，请安装支持 zstd 的 tar")
    dest.mkdir(parents=True, exist_ok=False)
    with subprocess.Popen([age, '-d', '-i', str(key)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as decrypt:
        with subprocess.Popen([tar, '-xf', '-', '-C', str(dest)], stdin=decrypt.stdout) as extract:
            decrypt.stdout.close()
            try:
                with decrypt.stdin as stream:
                    for i,p in enumerate(paths,1):
                        print(f"正在还原 {i}/{len(paths)}", flush=True)
                        with p.open('rb') as src:
                            shutil.copyfileobj(src,stream,length=1024**2)
            except BaseException:
                decrypt.kill()
                extract.kill()
                raise
            code, status = decrypt.wait(), extract.wait()
            if code or status or not (dest/'HiddenNarrative'/'README.md').exists():
                raise RuntimeError(f"恢复未完成，age 返回 {code}，tar 返回 {status}。请保留分卷并换新目录重试。")
    print("恢复完成", dest/'HiddenNarrative')

def main():
    parser = argparse.ArgumentParser(description="下载、验证和恢复 HiddenNarrative 加密快照")
    parser.add_argument("destination",type=Path,help="全新且不存在的目标目录")
    parser.add_argument("--key",type=Path,default=LOCAL/KEY_NAME if (LOCAL/KEY_NAME).is_file() else HERE/KEY_NAME)
    parser.add_argument("--age",type=Path)
    parser.add_argument("--parts",type=Path,help="分卷下载目录或已有分卷所在目录")
    parser.add_argument("--direct",action="store_true",help="下载时不使用系统的 HTTP 代理")
    parser.add_argument("--offline",action="store_true",help="只使用已下载的文件")
    parser.add_argument("--check-only",action="store_true",help="只下载和验卷，不解密")
    args = parser.parse_args()
    dest = args.destination.resolve()
    root = args.parts.resolve() if args.parts else dest.with_name(dest.name + '-parts')
    if not args.check_only:
        if dest.exists() or dest in root.parents or dest == root:
            parser.error("为保护已有文件，请选择尚不存在的目标目录，并将分卷放在其他目录")
        key = args.key.resolve(strict=True)
        age = select_age(args.age)
    root.mkdir(exist_ok=True,parents=True)
    file = obtain(root,SUMS,MANIFEST_HASH,args.offline,args.direct)
    entries = read_manifest(file)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(obtain,root,name,sha,args.offline,args.direct) for name,sha in entries]
        for i,future in enumerate(concurrent.futures.as_completed(futures),1):
            print(f"分卷校验通过 {i}/{len(entries)}",future.result().name,flush=True)
    if not args.check_only:
        unpack([root / name for name,sha in entries],key,age,dest)

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("操作未完成",str(e),file=sys.stderr)
        sys.exit(1)
