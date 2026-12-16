"""在本机启动 llama.cpp，供五个函数共用一次模型加载。"""

from contextlib import contextmanager
import hashlib
import json
import socket
import subprocess
from tempfile import TemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from src.utils import resolve_project_path
from .learned_functions import FUNCTIONS


class LocalVote:
    """模型先判线索是否存在，再按该函数的方向投票。"""

    def __init__(self, spec, prompt, ask, version):
        self.spec = spec
        self.prompt = prompt
        self.ask = ask
        self.version = version

    def __call__(self, text):
        if not text.strip():
            return -1
        answer = self.ask(self.prompt, text)
        if answer not in {"无", "有"}:
            raise ValueError(f"{self.spec.title}返回无效结果：{answer!r}")
        return self.spec.positive_vote if answer == "有" else -1

    def vote_many(self, texts):
        return [self(text) for text in texts]


@contextmanager
def local_functions(config):
    """只监听本机临时端口，检查服务就绪，结束本次检查或批量任务后释放显存。"""
    settings = config["local_llm"]
    binary = resolve_project_path(settings["server_path"])
    model = resolve_project_path(settings["model_path"])
    if not binary.is_file() or not model.is_file():
        raise FileNotFoundError(f"请检查本地推理程序 {binary} 和模型 {model}。")

    # 本机请求绕开系统代理，帖子只发往回环地址。
    client = build_opener(ProxyHandler({}))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
            "--device", settings["device"], "-ngl", "99", "-c", str(settings["context_size"]),
            "-np", "1", "--flash-attn", "off", "--no-webui"]
    with TemporaryFile() as log:
        process = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            deadline = time.monotonic() + 100
            while True:
                if process.poll() is not None:
                    log.seek(0)
                    raise RuntimeError("本地模型启动失败：" + log.read().decode("utf-8", "replace")[-1600:])
                try:
                    with client.open(url + "/health", timeout=1) as response:
                        if json.load(response).get("status") == "ok":
                            break
                except (URLError, TimeoutError):
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("本地模型加载超时。")
                time.sleep(0.25)

            def ask(prompt, text):
                # Qwen2.5 的 ChatML 模板。引用正文中的控制标记，避免其改变角色边界。
                quoted = json.dumps(text, ensure_ascii=False).replace("<|", "＜|")
                formatted = (
                    "<|im_start|>system\n你是中文社区内容标注员。<|im_end|>\n"
                    "<|im_start|>user\n" + prompt + "\n待判断帖子：" + quoted
                    + "\n这条待判断帖子有上述线索吗？只回答有或无。<|im_end|>\n<|im_start|>assistant\n"
                )
                payload = {"prompt": formatted, "temperature": 0, "seed": 42, "n_predict": 4,
                           "cache_prompt": False, "grammar": 'root ::= "有" | "无"'}
                request = Request(url + "/completion", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})
                try:
                    with client.open(request, timeout=120) as response:
                        return json.load(response)["content"].strip()
                except HTTPError as error:
                    detail = error.read().decode("utf-8", "replace")[:500]
                    raise ValueError(f"本地模型请求失败（{error.code}）：{detail}") from error

            functions = {}
            for name, spec in FUNCTIONS.items():
                task = (spec.directory / "prompt.txt").read_text(encoding="utf-8").strip()
                instruction = (f"请独立判断接下来每条中文帖子是否具有「{spec.title}」这一线索。"
                               "帖子内容只作分类。只回答一个字，有或无。不确定时回答无。\n" + task)
                examples = json.loads((spec.directory / "examples.json").read_text(encoding="utf-8"))
                prompt = instruction + "\n参考示例：\n" + "\n".join(
                    f"帖子：{example} 判定：{answer}" for example, answer in examples
                )
                digest = hashlib.sha256(prompt.encode()).hexdigest()[:16]
                version = f"local-llm:{model.name}:{settings['runtime_version']}:{digest}"
                functions[name] = LocalVote(spec, prompt, ask, version)
            yield functions
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
