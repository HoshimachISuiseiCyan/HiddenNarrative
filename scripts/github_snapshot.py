"""GitHub Releases client. Upload only verified assets of this run's draft."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import msvcrt
from pathlib import Path
import re
import subprocess
import threading
import time

import requests

from github_archive import Age, digest, pack


def matches(asset, sha, size):
    return (asset.get("state") == "uploaded" and asset.get("size") == size
            and asset.get("digest") == "sha256:" + sha)


class GitHub:
    def __init__(self, repo, root):
        self.repo = repo
        self.api = f"https://api.github.com/repos/{repo}"
        auth = subprocess.run(["git", "credential", "fill"], cwd=root, capture_output=True,
                              input=f"protocol=https\nhost=github.com\npath={repo}.git\n\n",
                              text=True, timeout=120)
        token = dict(line.split("=", 1) for line in auth.stdout.splitlines() if "=" in line).get("password")
        if auth.returncode or not token:
            raise RuntimeError("未取得 GitHub 凭据，请先通过 Git Credential Manager 登录。")
        self.headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"}
        self.local = threading.local()
        project = self.call("GET", "")
        if project.get("id") != 1499530535 or not project.get("permissions", {}).get("push"):
            raise ValueError("目标项目或推送权限不正确。")
        self.user = self.call("GET", "/user", account=True)["id"]

    def client(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers.update(self.headers)
        return self.local.session

    def call(self, method, path, account=False, **kwargs):
        base = "https://api.github.com" if account else self.api
        for attempt in range(5):
            try:
                r = self.client().request(method, base + path, allow_redirects=False,
                                          timeout=(20, 75), **kwargs)
                if r.status_code == 204:
                    return None
                if r.status_code in (200, 201):
                    return r.json()
                if r.status_code < 500 or method != "GET":
                    raise RuntimeError(f"GitHub 请求失败 HTTP {r.status_code}，请检查权限和网络。")
            except requests.RequestException:
                if method != "GET" or attempt == 4:
                    raise
            time.sleep(2**attempt)
        raise RuntimeError("GitHub 连接失败，请稍后双击重试。")

    def pages(self, path):
        page = 1
        while True:
            batch = self.call("GET", path, params={"page": page, "per_page": 100})
            yield from batch
            if len(batch) < 100:
                return
            page += 1

    def find_or_create(self, tag, commit, body):
        found = [r for r in self.pages("/releases") if r["tag_name"] == tag]
        if len(found) > 1:
            raise RuntimeError("存在同名 Release，已停止。")
        release = found[0] if found else self.call(
            "POST", "/releases", json={"tag_name": tag, "target_commitish": commit, "draft": True,
                                       "name": f"HiddenNarrative · {tag[9:]} 完整加密快照", "body": body})
        self.path = f"/releases/{int(release['id'])}"
        self.tag, self.commit = tag, commit
        self.upload = f"https://uploads.github.com/repos/{self.repo}{self.path}/assets"
        if (release["target_commitish"] != commit or release["tag_name"] != tag
                or release["author"]["id"] != self.user
                or release["upload_url"].split("{")[0] != self.upload):
            raise RuntimeError("Release 的目标、作者或上传地址发生变化。")
        return release

    def assets(self):
        return {a["name"]: a for a in self.pages(self.path + "/assets")}

    def clear_failed_slot(self, asset, name):
        draft = self.call("GET", self.path)
        if (not draft["draft"] or draft["tag_name"] != self.tag or draft["target_commitish"] != self.commit
                or draft["author"]["id"] != self.user):
            raise RuntimeError("草稿状态已变化。")
        path = "/releases/assets/" + str(int(asset["id"]))
        current = self.call("GET", path)
        if (current["name"] != name or current["state"] != "starter" or current.get("digest")
                or current["uploader"]["id"] != self.user or current["download_count"] != 0):
            raise RuntimeError(f"远端文件状态已变化，未覆盖 » {name}")
        self.call("DELETE", path)

    def upload_one(self, folder, item, existing):
        name, sha, size = item
        path = folder / name
        if not path.is_file() or path.stat().st_size != size or digest(path) != sha:
            raise ValueError(f"本地分卷丢失或摘要错误 » {name}")
        for attempt in range(12):
            try:
                if attempt:
                    existing = self.assets().get(name)
                if existing:
                    if matches(existing, sha, size):
                        return
                    if existing["state"] != "starter" or existing.get("digest"):
                        raise ValueError(f"远端存在同名的不同文件，禁止覆盖 » {name}")
                    if attempt < 2:
                        time.sleep(20)
                        continue
                    self.clear_failed_slot(existing, name)
                with path.open("rb") as src:
                    r = self.client().post(self.upload, params={"name": name}, data=src,
                                           headers={"Content-Type": "application/octet-stream"},
                                           allow_redirects=False, timeout=(25, 300))
                if r.status_code == 201:
                    asset = r.json()
                    if asset.get("name") != name or not matches(asset, sha, size):
                        raise RuntimeError(f"GitHub 上传校验失败 » {name}")
                    return
                if r.status_code in (401, 403, 404, 413) and "Retry-After" not in r.headers:
                    raise RuntimeError(f"上传失败 HTTP {r.status_code} » {name}")
                if "Retry-After" in r.headers:
                    time.sleep(int(r.headers["Retry-After"]))
            except requests.RequestException:
                pass
            print(f"连接中断，重试 {attempt+1}/12 » {name}")
            time.sleep(min(40, 4 * 2**attempt))
        raise RuntimeError(f"重试次数已用完，双击完整上传脚本可续传 » {name}")

    def publish(self, folder, metadata, body):
        tag = "snapshot-" + metadata["stamp"]
        release = self.find_or_create(tag, metadata["commit"], body)
        files = metadata["files"]
        found = self.assets()
        wanted = {name for name, _, _ in files}
        if set(found) - wanted:
            raise RuntimeError("Release 有意外的文件，已停止。")
        missing = [row for row in files if not matches(found.get(row[0], {}), *row[1:])]
        if release["draft"]:
            done = len(files) - len(missing)
            print(f"GitHub 已校验 {done}/{len(files)} 个附件。")
            with ThreadPoolExecutor(4) as pool:
                tasks = {pool.submit(self.upload_one, folder, row, found.get(row[0])): row[0]
                         for row in missing}
                try:
                    for task in as_completed(tasks):
                        task.result()
                        done += 1
                        print(f"校验通过 {done}/{len(files)}  {tasks[task]}")
                finally:
                    for task in tasks:
                        task.cancel()

        def verify_assets():
            remote = self.assets()
            if set(remote) != wanted or any(not matches(remote[n], h, s) for n, h, s in files):
                raise ValueError("远端附件数量、大小或摘要不匹配。")

        verify_assets()
        if release["draft"]:
            release = self.call("PATCH", self.path, json={"draft": False, "body": body, "make_latest": "true"})
        check = self.call("GET", "/releases/tags/" + tag)
        if check["id"] != release["id"] or check["draft"]:
            raise RuntimeError("Release 发布校验失败，请双击重试。")
        verify_assets()
        return check["html_url"]


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_restore(stamp, manifest_sha):
    src = Path(__file__).with_name("restore_snapshot.py").read_text("utf-8")
    for field, value in (("SNAPSHOT", stamp), ("MANIFEST_HASH", manifest_sha)):
        src, count = re.subn(rf'(?m)^{field} = "[0-9a-f-]+"$', f'{field} = "{value}"', src)
        if count != 1:
            raise RuntimeError(f"恢复脚本模板缺少 {field}")
    compile(src, "restore_snapshot.py", "exec")
    return src.encode("utf-8")


class Snapshot:
    def __init__(self, root, repo):
        self.root, self.repo = root, repo
        self.private = Path.home() / ".hidden-narrative-keys"
        self.age = Age(self.private)
        self.folder = root / ".git" / "hidden-narrative-release"
        self.state = self.folder / "pending.json"

    def __enter__(self):
        self.folder.mkdir(exist_ok=True)
        if self.folder.resolve() != self.folder:
            raise ValueError("临时目录不能是链接。")
        self.lock = (self.folder / "lock").open("a+b")
        try:
            self.lock.seek(0)
            msvcrt.locking(self.lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            self.lock.close()
            raise RuntimeError("另一个完整上传进程正在运行。") from None
        self.pending = self.state.is_file()
        return self

    @property
    def ready(self):
        return self.pending and "files" in json.loads(self.state.read_text("utf-8"))

    def __exit__(self, *exc):
        self.lock.close()

    def check(self):
        if self.private.resolve().is_relative_to(self.root.resolve()):
            raise RuntimeError("密钥目录必须位于项目外。")
        self.age.check()
        print("本机 age 与密钥加解密验证通过。")
        if self.pending:
            print("上次打包已完成，可以续传。" if self.ready else "上次打包未完成，将重新打包。")

    def build(self, meta):
        prefix = "HiddenNarrative-" + meta["stamp"] + ".tar.zst.age."
        # Only remove partial outputs of this unfinished local packing job.
        for file in self.folder.iterdir():
            if re.fullmatch(re.escape(prefix) + r"\d{3}", file.name) and not file.is_symlink():
                file.unlink()
        stats, files = pack(self.root, self.age, self.folder, prefix)
        manifest = self.folder / "SHA256SUMS.txt"
        manifest.write_bytes("".join(f"{h}  {n}\n" for n, h, _ in files).encode("ascii"))
        restore = self.folder / "restore_snapshot.py"
        restore.write_bytes(build_restore(meta["stamp"], digest(manifest)))
        for path in (manifest, restore):
            files.append((path.name, digest(path), path.stat().st_size))
        meta.update(stats=stats, files=files)
        save_json(self.state, meta)

    def publish(self, commit=None):
        if self.pending:
            meta = json.loads(self.state.read_text("utf-8"))
        else:
            meta = dict(commit=commit, stamp=datetime.now().strftime("%Y%m%d-%H%M%S"))
        stamp = meta["stamp"]
        if not re.fullmatch(r"\d{8}-\d{6}", stamp) or not re.fullmatch(r"[a-f0-9]{40}", meta["commit"]):
            raise ValueError("本机断点记录无效，已停止。")
        if "files" not in meta:
            if not commit or not re.fullmatch(r"[a-f0-9]{40}", commit):
                raise ValueError("打包前需要先同步 main。")
            meta["commit"] = commit
            save_json(self.state, meta)
            self.build(meta)
        files = meta["files"]
        parts = len(files) - 2
        expected = [f"HiddenNarrative-{stamp}.tar.zst.age.{i:03d}" for i in range(1, parts+1)]
        expected.extend(("SHA256SUMS.txt", "restore_snapshot.py"))
        if parts < 1 or [name for name, _, _ in files] != expected:
            raise ValueError("断点记录分卷列表有误。")
        stats = meta["stats"]
        size = sum(size for _, _, size in files[:-2]) / 2**30
        body = (
            f"项目完整加密快照，共 {stats['files']:,} 个文件，{parts} 个分卷，密文 {size:.2f} GiB。\n\n"
            "保存工作目录（不含根目录 .git），包括数据、模型和本机环境。私钥由项目所有者本机保管。"
            "分卷已在本机解密校验，SHA256SUMS.txt 包含各卷摘要。\n\n"
            "在本机下载本版本的 restore_snapshot.py，用 Python 3.11+、age 1.4 和支持 Zstandard 的 tar 还原。"
            "请指定尚不存在的目标目录。可运行 python restore_snapshot.py --help 查看其他参数。\n\n"
            "~~~powershell\npython -X utf8 .\\restore_snapshot.py E:\\HN-restore\n~~~"
        )
        url = GitHub(self.repo, self.root).publish(self.folder, meta, body)
        print("已发布并核验 " + url)
        receipt = self.private / ("snapshot-" + stamp + ".json")
        save_json(receipt, dict(meta, url=url))
        for name in expected:
            (self.folder / name).unlink(missing_ok=True)
        self.state.unlink()
        print("本次备份的临时分卷已清理。")
