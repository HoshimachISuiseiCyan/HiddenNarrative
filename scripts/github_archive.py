"""Stream the working folder through tar, Zstandard and age, then verify decryption."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import stat
from subprocess import PIPE, Popen, run
import tarfile

import zstandard


AGE_SHA = "9524968f96e3295ff5366c722aa60270e6833f3e4f6886660558fba34fc377a7"
KEY_NAME = "HiddenNarrative-20261217.agekey"
PART_SIZE = 64 * 1024**2


def digest(path):
    h = sha256()
    with path.open("rb") as src:
        while chunk := src.read(1024**2):
            h.update(chunk)
    return h.hexdigest()


class Age:
    def __init__(self, private):
        self.exe = private / "age.exe"
        self.key = private / KEY_NAME
        self.recipient = private / "recipient.txt"

    def encrypt(self):
        return [self.exe, "-e", "-R", self.recipient]

    def decrypt(self):
        return [self.exe, "-d", "-i", self.key]

    def check(self):
        if not self.key.is_file() or not self.recipient.is_file() or not self.exe.is_file():
            raise FileNotFoundError("本机缺少密钥、recipient.txt 或 age.exe，请检查 " + str(self.key.parent))
        if digest(self.exe) != AGE_SHA:
            raise ValueError("本机 age.exe 校验失败。")
        probe = os.urandom(64)
        encoded = run(self.encrypt(), input=probe, stdout=PIPE, check=True).stdout
        if run(self.decrypt(), input=encoded, stdout=PIPE, check=True).stdout != probe:
            raise ValueError("本机加密、解密密钥不匹配。")


class HashWriter:
    def __init__(self, dest):
        self.dest = dest
        self.hash = sha256()

    def write(self, data):
        n = self.dest.write(data)
        if n != len(data):
            raise OSError("写入加密进程失败。")
        self.hash.update(data)
        return n

    def flush(self):
        self.dest.flush()


def require_regular(path):
    s = path.lstat()
    if (getattr(s, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            or not (stat.S_ISDIR(s.st_mode) or stat.S_ISREG(s.st_mode))):
        raise ValueError(f"目录中发现外部链接或特殊文件，已停止 » {path}")
    return s


def raise_error(error):
    raise error


def write_tar(root, dest, key):
    counts = dict(files=0, dirs=0, bytes=0, hardlinks=0)
    links = {}
    key_id = key.stat()
    with tarfile.open(fileobj=dest, mode="w|", format=tarfile.PAX_FORMAT, bufsize=2**20) as tar:
        tar.copybufsize = 512 * 1024
        for directory, sub, files in os.walk(root, onerror=raise_error):
            folder = Path(directory)
            if folder == root:
                sub[:] = [name for name in sub if name.lower() != ".git"]
            sub.sort()
            for name in sub:
                require_regular(folder / name)
            for path in [folder, *(folder / name for name in sorted(files))]:
                s = require_regular(path)
                info = tarfile.TarInfo("HiddenNarrative" if path == root else
                                       "HiddenNarrative/" + path.relative_to(root).as_posix())
                info.mode = s.st_mode & 0o777
                info.mtime = s.st_mtime_ns // 10**9
                if stat.S_ISDIR(s.st_mode):
                    counts["dirs"] += 1
                    info.type = tarfile.DIRTYPE
                    tar.addfile(info)
                    continue
                if path.suffix.lower() == ".agekey" or os.path.samestat(s, key_id):
                    raise ValueError("项目内检测到密钥文件，请移到项目外再备份。")
                counts["files"] += 1
                counts["bytes"] += s.st_size
                identity = s.st_dev, s.st_ino
                if identity in links:
                    info.type = tarfile.LNKTYPE
                    info.linkname = links[identity]
                    counts["hardlinks"] += 1
                    tar.addfile(info)
                else:
                    if s.st_nlink > 1:
                        links[identity] = info.name
                    info.size = s.st_size
                    with path.open("rb") as src:
                        tar.addfile(info, src)
                        now = os.fstat(src.fileno())
                        if (not os.path.samestat(now, s) or s.st_mtime_ns != now.st_mtime_ns
                                or s.st_size != now.st_size):
                            raise RuntimeError(f"文件在打包期间发生变化 » {path}")
                if counts["files"] % 10000 == 0:
                    print(f"已打包 {counts['files']:,} 个文件")
    return counts


def split(process, folder, prefix):
    parts = []
    try:
        while data := process.stdout.read(PART_SIZE):
            path = folder / f"{prefix}{len(parts)+1:03d}"
            with path.open("xb") as out:
                out.write(data)
            parts.append((path.name, sha256(data).hexdigest(), len(data)))
            if len(parts) % 10 == 0:
                print(f"已完成 {len(parts)} 个加密分卷")
            if len(parts) > 998:
                raise ValueError("分卷数过多，请增大 PART_SIZE 后重试。")
        return parts
    except BaseException:
        process.kill()
        raise


def verify(age, folder, parts, expected):
    def feed(proc):
        with proc.stdin:
            for name, sha, size in parts:
                data = (folder / name).read_bytes()
                if len(data) != size or sha256(data).hexdigest() != sha:
                    raise ValueError(f"本机分卷校验失败 » {name}")
                proc.stdin.write(data)

    h = sha256()
    with ThreadPoolExecutor(1) as pool, Popen(age.decrypt(), stdin=PIPE, stdout=PIPE) as p:
        task = pool.submit(feed, p)
        try:
            while chunk := p.stdout.read(1024**2):
                h.update(chunk)
            task.result()
            if p.wait() or h.hexdigest() != expected:
                raise ValueError("加密前后摘要不一致，已停止。")
        except BaseException:
            p.kill()
            raise


def pack(root, age, folder, prefix):
    if (root in folder.parents or folder == root) and root / ".git" not in folder.parents:
        raise ValueError("分卷不能放在待打包目录内。")
    print("开始完整打包。请暂时关闭训练、标注等会写入项目的程序。")
    with ThreadPoolExecutor(1) as pool, Popen(age.encrypt(), stdin=PIPE, stdout=PIPE) as p:
        task = pool.submit(split, p, folder, prefix)
        writer = HashWriter(p.stdin)
        try:
            compressor = zstandard.ZstdCompressor(level=5, threads=5, write_checksum=True)
            with p.stdin, compressor.stream_writer(writer, closefd=False) as compressed:
                counts = write_tar(root, compressed, age.key)
            parts = task.result()
            if p.wait() or not parts:
                raise RuntimeError("age 加密失败。")
        except BaseException:
            p.kill()
            if task.done() and task.exception():
                task.result()
            raise
    print(f"正在本地解密并核验 {len(parts)} 个分卷…")
    verify(age, folder, parts, writer.hash.hexdigest())
    return counts, parts
