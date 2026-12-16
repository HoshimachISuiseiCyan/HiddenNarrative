"""Windows 双击入口：复用本应用，或在可绑定的本机端口启动 Streamlit。"""
from contextlib import contextmanager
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

import psutil

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
ADDRESS = CACHE / "web-address.json"
HOST = "127.0.0.1"
APP = ROOT / "app.py"
DEFAULT_PORT = 8502
LOCAL_HTTP = build_opener(ProxyHandler({}))


def address(port):
    return f"http://{HOST}:{port}/"


def healthy(port):
    try:
        with LOCAL_HTTP.open(address(port) + "_stcore/health", timeout=0.5) as response:
            return response.read(3) == b"ok"
    except (OSError, URLError):
        return False


def existing_port():
    """健康检查只能说明 Streamlit 可用，还要核对监听进程实际运行的脚本。"""
    listeners = psutil.net_connections(kind="tcp4")
    for conn in sorted(listeners, key=lambda c: c.laddr.port != DEFAULT_PORT):
        if conn.status != psutil.CONN_LISTEN or conn.laddr.ip != HOST or not conn.pid:
            continue
        try:
            process = psutil.Process(conn.pid)
            if process.name().lower() not in ("python.exe", "pythonw.exe"):
                continue
            args = process.cmdline()
            if len(args) < 5 or args[1:4] != ["-m", "streamlit", "run"]:
                continue
            if (Path(process.cwd()) / args[4]).resolve() != APP:
                continue
        except (psutil.Error, OSError):
            continue
        if healthy(conn.laddr.port):
            return conn.laddr.port
    return None


def show(port):
    url = f"http://localhost:{port}/"
    staged = ADDRESS.with_suffix(".tmp")
    staged.write_text(json.dumps({"port": port, "url": url}), encoding="utf-8")
    staged.replace(ADDRESS)
    print(f"函数一已就绪：{url}", flush=True)
    if os.getenv("STREAMLIT_SERVER_HEADLESS", "").lower() != "true":
        try:
            webbrowser.open(url)
        except (OSError, webbrowser.Error):
            print("未能自动打开浏览器，请使用上方地址。", flush=True)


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


def prepare():
    """已有服务直接复用，仅在冷启动时校验运行环境和模型。"""
    check = ("import joblib, streamlit, torch, pandas, sklearn; "
             "from streamlit.components.v2 import component; "
             "from transformers import BertForSequenceClassification, BertTokenizerFast")
    if subprocess.run([sys.executable, "-c", check], cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
                       cwd=ROOT, check=True)
    subprocess.run([sys.executable, "download_model.py"], cwd=ROOT, check=True)
    if not (ROOT / "models" / "direct_insult.joblib").exists():
        subprocess.run([sys.executable, "detector.py", "train"], cwd=ROOT, check=True)


def start():
    with startup_lock():
        last = existing_port()
        if last:
            show(last)
            return None
        prepare()
        # 留出其他函数的常用端口 8503–8506，端口均忙时由系统分配。
        for candidate in (DEFAULT_PORT, *range(8510, 8520), 0, 0, 0):
            port = available(candidate)
            if port is None:
                continue
            print(f"正在启动函数一，端口 {port}…", flush=True)
            proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(APP),
                                     "--server.address", HOST, "--server.port", str(port),
                                     "--server.headless", "true",
                                     "--browser.serverAddress", "localhost"], cwd=ROOT)
            try:
                deadline = time.monotonic() + 110
                while proc.poll() is None:
                    if healthy(port) and existing_port() == port:
                        show(port)
                        return proc
                    if time.monotonic() >= deadline:
                        raise RuntimeError("函数一未能按时就绪，请查看上方服务日志。")
                    time.sleep(0.25)
                if available(port) is not None:
                    raise RuntimeError(f"函数一服务提前退出，退出码 {proc.returncode}。")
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
