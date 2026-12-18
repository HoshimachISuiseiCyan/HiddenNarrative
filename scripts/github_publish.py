"""Windows entry point for publishing HiddenNarrative. Run with --check to preview."""
import argparse
from datetime import datetime
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = "HoshimachISuiseiCyan/HiddenNarrative"
URL = "https://github.com/" + REPO
REMOTE = "refs/remotes/origin/main"
# Allow source files under src/data and src/models but never local model/data roots.
BLOCKED = {".git", ".venv", "venv", "__pycache__", "cache", "runtime", ".streamlit",
           ".pytest_cache", "results", "output", "数据集", ".hidden-narrative-keys"}
SECRET = re.compile(
    rb"AGE-SECRET-KEY-[A-Z0-9-]{15,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    rb"(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[a-zA-Z0-9_-]{20,}|"
    rb"""(?i:(?:api[_-]?key|password|access[_-]?token|secret[_-]?key)\s*['"]?\s*[:=]\s*['"][^'"\r\n]{8,}['"])"""
)


def git(*args, data=None):
    result = subprocess.run(["git", "-c", "core.quotepath=false", *args], cwd=ROOT,
                            input=data, stdout=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"Git {args[0]} 失败，请检查登录、网络、分支及上方提示。")
    return result.stdout


def paths(*args):
    return set(git(*args, "-z").decode("utf-8").strip("\0").split("\0")) - {""}


def check_name(name):
    path = PurePosixPath(name.lower())
    dirs = set(path.parts[:-1])
    if (dirs & BLOCKED or any(p.startswith(".env") for p in path.parts)
            or (dirs & {"data", "models"} and path.parts[0] != "src")
            or any(word in path.name for word in ("secret", "credential", ".agekey", ".pem"))
            or not (path.suffix in {".py", ".md", ".bat", ".js", ".css"}
                    or path.name == "requirements.txt"
                    or str(path) in {".gitignore", "config/config.yaml"}
                    or (str(path.parent) == "config/dictionaries" and path.suffix == ".txt")
                    or (path.name in {"examples.json", "prompt.txt"}
                        and ("baseline" in dirs or "functions" in dirs)))):
        raise ValueError(f"拒绝公开此路径，请检查暂存区和 .gitignore » {name}")


def check_content(name, data):
    if len(data) > 4 * 1024**2 or b"\0" in data or SECRET.search(data):
        raise ValueError(f"疑似包含密钥、二进制或大文件，已阻止公开 » {name}")


def audit(tree, seen):
    """Check exact Git objects, including changes later reverted in local commits."""
    batch = []
    for line in git("ls-tree", "-r", "-l", "-z", tree).split(b"\0"):
        if not line:
            continue
        meta, raw = line.split(b"\t", 1)
        mode, kind, oid, size = meta.split()
        name = raw.decode("utf-8")
        check_name(name)
        if mode not in (b"100644", b"100755") or kind != b"blob" or int(size) > 4 * 1024**2:
            raise ValueError(f"拒绝公开链接、子仓库或大文件 » {name}")
        if oid not in seen:
            seen.add(oid)
            batch.append((name, oid, int(size)))
    if batch:
        buf = git("cat-file", "--batch", data=b"".join(oid + b"\n" for _, oid, _ in batch))
        pos = 0
        for name, oid, size in batch:
            end = buf.index(b"\n", pos)
            if buf[pos:end].split() != [oid, b"blob", str(size).encode()]:
                raise RuntimeError("Git 对象读取失败。")
            check_content(name, buf[end+1:end+1+size])
            pos = end + size + 2


def check_repo():
    if not (ROOT / ".git").is_dir() or git("branch", "--show-current").strip() != b"main":
        raise RuntimeError("请在 HiddenNarrative 原仓库的 main 分支运行。")
    for args in [(), ("--push",)]:
        urls = git("remote", "get-url", *args, "--all", "origin").decode().splitlines()
        if len(urls) != 1 or urls[0].removesuffix(".git") != URL:
            raise RuntimeError("origin 不是指定仓库，已停止以防误传。")
    for flag in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-apply", "rebase-merge"):
        if (ROOT / ".git" / flag).exists():
            raise RuntimeError("请先完成当前 Git 操作。")


def publish_code(preview):
    check_repo()
    print("公开源码  " + URL)
    if not preview:
        git("fetch", "--no-tags", "origin", "refs/heads/main:" + REMOTE)
    if git("merge-base", REMOTE, "HEAD").strip() != git("rev-parse", REMOTE).strip():
        raise RuntimeError("远端已有新提交，请先合并 main。脚本不会强推。")
    seen = set()
    for commit in git("rev-list", REMOTE + "..HEAD").decode().splitlines():
        audit(commit, seen)
    staged = paths("diff", "--cached", "--no-renames", "--name-only")
    modified = paths("diff", "--no-renames", "--name-only")
    new = paths("ls-files", "--others", "--exclude-standard")
    if staged & modified:
        raise RuntimeError("发现部分暂存的文件，请先完成暂存或提交。")
    audit(git("write-tree").decode().strip(), seen)
    working = modified | new
    for name in sorted(staged | working):
        print("  " + ("新增  " if name in new else "变更  ") + name)
        path = ROOT / name
        if name in working and (path.exists() or path.is_symlink()):
            check_name(name)
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4 * 1024**2:
                raise ValueError(f"拒绝公开链接、子仓库或大文件 » {name}")
            check_content(name, path.read_bytes())
    if preview:
        print(f"本地检查通过。{len(staged | modified | new)} 个文件有变化，未提交或推送。")
        return
    if new and input("上方新增文件将公开。确认不含私密内容请键入 Y 并回车 » ").strip().lower() != "y":
        raise RuntimeError("已取消，未上传。")
    if modified or new:
        spec = b"".join(name.encode("utf-8") + b"\0" for name in sorted(modified | new))
        git("--literal-pathspecs", "add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul", data=spec)
    tree = git("write-tree").decode().strip()
    audit(tree, seen)
    if tree != git("rev-parse", "HEAD^{tree}").decode().strip():
        git("commit", "-m", "更新 HiddenNarrative 源码与说明 " + datetime.now().strftime("%Y-%m-%d %H:%M"))
    commit = git("rev-parse", "HEAD").decode().strip()
    if commit != git("rev-parse", REMOTE).decode().strip():
        audit(commit, seen)
        git("-c", "push.followTags=false", "push", "origin", commit + ":refs/heads/main")
    if git("ls-remote", "--refs", "origin", "refs/heads/main").decode().split()[0] != commit:
        raise RuntimeError("GitHub 分支验证失败，请检查远端。")
    print("GitHub main 已同步  " + commit[:12])
    return commit


def main():
    parser = argparse.ArgumentParser(description="上传公开代码，可选完整加密备份")
    parser.add_argument("--check", action="store_true", help="仅在本地检查，不提交、不联网")
    parser.add_argument("--snapshot", action="store_true", help="上传代码并发布完整加密快照")
    args = parser.parse_args()
    if args.snapshot:
        try:
            from github_snapshot import Snapshot
        except ModuleNotFoundError as e:
            raise RuntimeError("完整上传需要 Windows、requests 和 zstandard。可运行 python -m pip install requests zstandard") from e
        check_repo()
        with Snapshot(ROOT, REPO) as backup:
            backup.check()
            if backup.ready and not args.check:
                print("检测到未完成的快照。本次仅续传原快照，之后的新改动可再次双击上传。")
                backup.publish()
            else:
                commit = publish_code(args.check)
                if not args.check:
                    backup.publish(commit)
    else:
        publish_code(args.check)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print("操作未完成。", str(exc) or "已取消", file=sys.stderr)
        sys.exit(1)
