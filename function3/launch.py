"""Windows 双击入口：复用本应用，或在可绑定的本机端口启动 Streamlit。"""
from contextlib import contextmanager
from hashlib import sha256
import json
import msvcrt
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener
import webbrowser

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
ADDRESS = CACHE / "web-address.json"
HOST = "127.0.0.1"
# 每个项目目录有自己的健康检查路径，避免把其他 Streamlit 页面当成函数三。
ROUTE = "function3-" + sha256(os.fsencode(os.path.normcase(str(ROOT)))).hexdigest()[:8]
LOCAL_HTTP = build_opener(ProxyHandler({}))


def address(port):
    return f"http://{HOST}:{port}/{ROUTE}/"


def healthy(port):
    try:
        with LOCAL_HTTP.open(address(port) + "_stcore/health", timeout=0.5) as response:
            return response.read(3) == b"ok"
    except (OSError, URLError):
        return False


def show(port):
    url = address(port)
    print(f"函数三已就绪：{url}", flush=True)
    if os.getenv("STREAMLIT_SERVER_HEADLESS", "").lower() != "true":
        webbrowser.open(url)


def available(port):
    # Windows 的保留端口可能没有监听进程，同样需要通过实际绑定判断。
    try:
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind((HOST, port))
            return probe.getsockname()[1]
    except OSError:
        return None


@contextmanager
def startup_lock():
    """仅串行化启动过程；服务就绪后，下一次双击可以马上打开已有页面。"""
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "web-start.lock").open("a+b") as lock:
        deadline = time.monotonic() + 125
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("另一个启动窗口仍在初始化，请查看该窗口。")
                time.sleep(0.25)
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def start():
    with startup_lock():
        try:
            last = json.loads(ADDRESS.read_text(encoding="utf-8"))["port"]
        except (OSError, ValueError, KeyError, TypeError):
            last = None
        if type(last) is int and 0 < last < 65536 and healthy(last):
            show(last)
            return None
        # 优先固定端口；连续端口都被占用时，让系统分配端口。
        for candidate in (*range(8504, 8514), 0, 0, 0):
            port = available(candidate)
            if port is None:
                continue
            print(f"正在启动函数三，端口 {port}…", flush=True)
            proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT/"app.py"),
                                     "--server.address", HOST, "--server.port", str(port),
                                     "--server.baseUrlPath", ROUTE, "--server.headless", "true",
                                     "--browser.serverAddress", HOST], cwd=ROOT)
            try:
                deadline = time.monotonic() + 110
                while proc.poll() is None:
                    if healthy(port):
                        staged = ADDRESS.with_suffix(".tmp")
                        staged.write_text(json.dumps({"port":port}), encoding="utf-8")
                        staged.replace(ADDRESS)
                        show(port)
                        return proc
                    if time.monotonic() >= deadline:
                        raise RuntimeError("函数三未能按时就绪，请查看上方服务日志。")
                    time.sleep(0.25)
                if available(port) is not None:
                    raise RuntimeError(f"函数三服务提前退出，退出码 {proc.returncode}。")
                # 预检查之后被其他程序抢占时，改用下一个端口。
            except BaseException:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
                raise
        raise RuntimeError("未能绑定本机端口。")


if __name__ == "__main__":
    child = start()
    if child is not None:
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:
            if child.poll() is None:
                child.terminate()
                child.wait()
