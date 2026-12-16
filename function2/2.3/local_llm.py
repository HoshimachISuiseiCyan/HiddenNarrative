"""仅在本机加载 GGUF。2.3 的各个入口共用一个串行推理实例。"""
import atexit
import ctypes
from contextlib import contextmanager
import msvcrt
from pathlib import Path
import json
import os
import secrets
import socket
import subprocess
import threading
import time

import psutil
import requests
from download_model import CACHE, MODEL, SERVER, ROOT


REGISTRY = CACHE / "inference.json"
IDLE = 180


def default_layers():
    """Windows 还需为显卡映射预留系统提交额度，按可用额度控制装载层数。"""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (key, ctypes.c_uint64) for key in ("total_ram", "ram", "total_commit", "commit",
                                                "total_space", "space", "extended")]
    state = MemoryStatus()
    state.length = ctypes.sizeof(state)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        return 8
    gb = state.commit / (1024 ** 3)
    for minimum, layers in ((6., 32), (4.5, 22), (3.5, 12), (2.9, 8), (2.5, 4)):
        if gb >= minimum:
            return layers
    return 0


@contextmanager
def server_lock():
    """锁覆盖启动、单次推理和退出，避免另一个 Python 在推理途中回收模型。"""
    CACHE.mkdir(exist_ok=True)
    with (CACHE/"inference.lock").open("a+b") as lock:
        until = time.monotonic()+330
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                if time.monotonic() >= until:
                    raise RuntimeError("本地模型繁忙，请稍后重试。")
                time.sleep(.1)
        yield


def listening(pid,port):
    process = psutil.Process(pid)
    return (Path(process.exe()).resolve()==SERVER.resolve() and str(MODEL) in process.cmdline()
            and any(c.laddr.ip=="127.0.0.1" and c.laddr.port==port and c.status==psutil.CONN_LISTEN
                    for c in process.net_connections("tcp4")))


class LocalModel:
    def __init__(self):
        self.lock = threading.RLock()
        self.proc = None
        self.timer = None
        self.max_layers = None
        self.loaded_layers = 0
        self.client = requests.Session()
        self.client.trust_env = False
        atexit.register(self.close)

    def stop_owned(self):
        if self.timer:
            self.timer.cancel()
        if self.proc:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            if REGISTRY.is_file():
                try:
                    if json.loads(REGISTRY.read_text(encoding="utf8"))["pid"] == self.proc.pid:
                        REGISTRY.unlink(missing_ok=True)
                except (ValueError, KeyError):
                    pass
        self.proc = None

    def close(self, idle=False):
        if not self.proc:
            return
        with self.lock, server_lock():
            if idle and REGISTRY.exists() and time.time()-REGISTRY.stat().st_mtime < IDLE:
                self.schedule_close()
                return
            self.stop_owned()

    def schedule_close(self):
        if self.timer:
            self.timer.cancel()
        if self.proc:
            self.timer = threading.Timer(IDLE,self.close,kwargs={"idle":True})
            self.timer.daemon = True
            self.timer.start()

    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        self.proc = None
        self.log = CACHE / 'llama.log'
        if REGISTRY.exists():
            try:
                state = json.loads(REGISTRY.read_text(encoding="utf8"))
                port = int(state["port"])
                if listening(int(state["pid"]),port):
                    self.url = f"http://127.0.0.1:{port}"
                    self.client.headers["Authorization"] = "Bearer " + state["key"]
                    return
            except (OSError,ValueError,KeyError,psutil.Error):
                pass
            REGISTRY.unlink(missing_ok=True)
        if not SERVER.exists() or not MODEL.exists():
            raise RuntimeError("本地权重或运行库缺失，请运行 start.bat 修复。")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        key = secrets.token_urlsafe(32)
        self.client.headers["Authorization"] = "Bearer " + key
        args = [str(SERVER), "-m", str(MODEL), "--host", "127.0.0.1", "--port", str(port),
                "-c", "2048", "-np", "1", "-t", "5", "-b", "128", "-ub", "64", "--no-repack", "--fit", "off",
                "--offline", "--no-webui", "--no-slots", "--no-mmproj", "--no-agent",
                "--no-chat-input-special", "--jinja", "--sleep-idle-seconds", str(IDLE), "-lv", "2"]
        args.extend(["--cache-ram","0"])
        layers = self.max_layers
        if layers is None:
            layers = int(os.getenv("FN23_GPU_LAYERS", default_layers()))
        if os.getenv("FN23_CPU") == "1" or layers == 0:
            args.extend(["--device","none","-ngl", "0","--no-kv-offload"])
        else:
            # 低系统提交额度下全卸载可能在准备 CUDA 缓冲时失败。
            args.extend(["-ngl", str(layers)])
        self.loaded_layers = int(args[args.index("-ngl")+1])
        CACHE.mkdir(exist_ok=True)
        with self.log.open("wb") as log:
            log.write(("GPU layers: "+args[args.index("-ngl")+1]+"\n").encode())
            log.flush()
            self.proc = subprocess.Popen(args, env=dict(os.environ, LLAMA_API_KEY=key),
                                         cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
        until = time.monotonic() + 120
        while self.proc.poll() is None and time.monotonic() < until:
            try:
                response = self.client.get(self.url + "/health", timeout=1, allow_redirects=False)
                if response.status_code == 200 and listening(self.proc.pid,port):
                    state = dict(pid=self.proc.pid,port=port,key=key)
                    REGISTRY.write_text(json.dumps(state),encoding="utf8")
                    return
            except (requests.RequestException, psutil.NoSuchProcess):
                pass
            time.sleep(.2)
        self.stop_owned()
        raise RuntimeError(f"无法加载本地模型，请查看 {self.log}。可设置 FN23_CPU=1 后重试。")

    def generate(self, system, data, schema, *, scores=False):
        for attempt in range(3):
            try:
                return self._generate(system,data,schema,scores=scores)
            except RuntimeError:
                # Windows 系统提交额度会波动。只重启当前实例自己启动的服务。
                log = CACHE / "llama.log"
                tail = log.read_text(encoding="utf8", errors="ignore")[-1600:] if log.exists() else ""
                if attempt == 2 or self.loaded_layers == 0 or not any(s in tail.lower() for s in
                        ("bad allocation","out of memory","failed to allocate","unable to allocate","context_buffer != null","alloc failed","not enough memory")):
                    raise
                with self.lock, server_lock():
                    if self.proc is None and REGISTRY.exists():
                        raise
                    self.stop_owned()
                    (CACHE / "load-retry.log").write_text(tail, encoding="utf-8")
                    self.max_layers = min(8, self.loaded_layers // 2) if attempt == 0 and self.loaded_layers > 8 else 0

    def _generate(self, system, data, schema, *, scores=False):
        # 帖子只作为用户消息中的 JSON 字段。禁用环境代理和 HTTP 跳转。
        body = dict(messages=[dict(role="system", content=system),
                              dict(role="user", content=json.dumps(data, ensure_ascii=False))],
                    temperature=0, seed=23, max_tokens=96,
                    chat_template_kwargs={"enable_thinking": False},
                    response_format={"type":"json_schema", "schema":schema})
        if scores:
            body.update(logprobs=True, top_logprobs=20)
        with self.lock, server_lock():
            self.start()
            if self.timer:
                self.timer.cancel()
            try:
                r = self.client.post(self.url + "/v1/chat/completions", json=body,
                                     timeout=(5, 200), allow_redirects=False)
                if r.status_code != 200:
                    raise RuntimeError(f"本地推理返回 {r.status_code}，请查看 {self.log}。")
                answer = r.json()["choices"][0]
                if answer["finish_reason"] != "stop":
                    raise RuntimeError("模型输出未完成，请分段检查。")
                parsed = json.loads(answer["message"]["content"])
                if scores:
                    return parsed, answer["logprobs"]["content"]
                return parsed
            except (KeyError, IndexError, ValueError, requests.RequestException) as exc:
                raise RuntimeError(f"本地推理未返回有效结果，请重试或查看 {self.log}。") from exc
            finally:
                if REGISTRY.exists():
                    REGISTRY.touch()
                self.schedule_close()


llm = LocalModel()
