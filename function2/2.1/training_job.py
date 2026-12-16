"""用新的 Python 进程运行一次函数 2.1训练，切页和刷新不打断训练。"""
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import time, sleep
from uuid import uuid4

import psutil

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "results" / "训练清单"
STATUS = JOBS / "status.json"
HEAD = ROOT / "models" / "initial_attack.joblib"


def version(path=HEAD):
    return sha256(HEAD.name.encode() + path.read_bytes()).hexdigest() if path.exists() else ""


def save(path, data):
    tmp = path.with_name(uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    for attempt in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            sleep(.05)


def status():
    if not STATUS.exists():
        return {}
    info = json.loads(STATUS.read_text(encoding="utf8"))
    if info["state"] == "running":
        try:
            process = psutil.Process(info["pid"])
            if process.create_time() > info["started"] + 2 or not process.is_running():
                raise psutil.NoSuchProcess(info["pid"])
        except psutil.NoSuchProcess:
            info.update(state="failed", text="训练进程意外退出，请查看本次日志后重试。")
    return info


def start(base_version, digest, recalibrate=False):
    import msvcrt
    JOBS.mkdir(exist_ok=True, parents=True)
    with (JOBS / "start.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        if status().get("state") == "running":
            raise ValueError("训练正在进行，请查看进度。")
        if base_version != version():
            raise ValueError("模型已变更，请刷新训练清单。")
        run = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]
        folder = JOBS / run
        folder.mkdir()
        with (folder / "train.log").open("wb") as log:
            cmd = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), run]
            if recalibrate:
                cmd.append("--recalibrate")
            proc = subprocess.Popen(cmd,
                                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        save(STATUS, dict(run=run, state="running", percent=0, text="启动独立训练进程",
                          started=time(), pid=proc.pid, base=base_version, digest=digest))
    return run


def worker(run, recalibrate=False):
    for _ in range(100):
        info = status()
        if info.get("run") == run and info.get("state") == "running":
            # Windows 的虚拟环境启动器与实际解释器可能有不同进程号。
            info["pid"] = os.getpid()
            info["started"] = time()
            break
        sleep(.1)
    else:
        raise RuntimeError("未获得本次训练任务。")
    folder = JOBS / run

    def progress(percent, text, **kwargs):
        info.update(percent=percent, text=text, **kwargs)
        save(STATUS, info)

    try:
        progress(1, "加载本地模型和训练代码")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        import joblib
        import review_data as r
        import training_plan as plans
        from threadpoolctl import threadpool_limits
        progress(4, "读取人工标注、弱标签和人工修正，核对训练清单")
        if version() != info["base"]:
            raise ValueError("启动期间模型已变更，请重新核对清单。")
        old = joblib.load(HEAD) if HEAD.exists() else None
        plan = plans.build(old)
        if plan["digest"] != info["digest"]:
            raise ValueError("材料已变化，请刷新后按新清单重新训练。")
        save(folder / "manifest.json", plan["entries"])
        counts = plans.counts(plan["entries"])
        total = sum(counts.values())
        test_key = r.signature(r.files("test"))
        progress(7, f"已锁定 {total:,} 条，载入编码器", counts=counts, total=total)
        with threadpool_limits(limits=2, user_api="blas"):
            if recalibrate:
                # Only the opt-in validation refresh can reuse weights. Normal training always fits.
                progress(75, "核对原分类器与全部训练记录，仅更新验证门槛", recalibrated=True)
                import detector as d
                from spans.model import text_key
                if not old or not old.get("training_run"):
                    raise ValueError("缺少可复用的原模型")
                prior = JOBS / old["training_run"] / "manifest.json"
                if (json.loads(prior.read_text(encoding="utf8")) != plan["entries"]
                        or old["revision"] != d.FORMAT
                        or old["head"].get("initial_scale",1.7) != d.INITIAL_SCALE
                        or old["weak_weight"] != plans.WEAK_WEIGHT
                        or old["review_versions"] != plan["reviews"]
                        or old["teacher_rows"] != plan["teacher"]):
                    raise ValueError("训练材料或特征版本有变，请完整重训。")
                dev=plan["dev"]
                dt=[row["text"] for row in dev]
                ds=r.engine().features.extract(dt)
                head=old["head"]
                raw=head["classifier"].decision_function(d.matrix(dt,ds,head))
                cut,f1=d.threshold(raw,len(dt),ds,dev)
                bundle=dict(old,cut=cut,dev_f1=f1,dev_n=len(dt),dev_keys={text_key(t) for t in dt},
                            families={row["family"] for row in plan["entries"]+dev if row.get("family") and not row.get("skip")},
                            training_digest=plan["digest"],calibrated_from=old["training_run"])
                bundle.pop("seed_comparison",None)
            else:
                bundle = r.engine().train(plan=plan, progress=progress, publish=False)
        if (bundle["training_counts"] != counts or bundle["pool_token"] != plan["token"]
                or bundle["pool_used"] != counts.get(plans.POOL, 0) or len(bundle["used_keys"]) != total):
            raise RuntimeError("模型采用量与清单不一致，保留原模型。")
        progress(93, "在独立测试集上评估新模型")
        test_rows, metrics = r.first_test(bundle)
        save(folder / "test_predictions.json", test_rows)
        # 在相同验证、测试划分上重训仅使用参考与修正的对照，不发布该对照模型。
        seed_plan = dict(plan,entries=[x for x in plan["entries"] if x["kind"] in (plans.BASE,plans.FIX)],teacher=[])
        if len({s["label"] for s in seed_plan["entries"] if not s["skip"]})==2 and len(seed_plan["entries"])<total:
            progress(95, "对照实验 · 只用参考样本与人工修正")
            with threadpool_limits(limits=2, user_api="blas"):
                base = r.engine().train(plan=seed_plan,publish=False)
            base_rows, baseline = r.first_test(base)
            save(folder / "seed_predictions.json", base_rows)
            save(folder / "seed_metrics.json", baseline)
            bundle["seed_comparison"] = {"test_key": test_key,"metrics":baseline}
        if r.signature(r.files("test")) != test_key:
            raise ValueError("测试集已变更，请重新训练。")
        if metrics:
            save(folder / "metrics.json", metrics)
        progress(98, "核验训练记录、备份原模型并切换版本")
        bundle["training_run"] = run
        staged = folder / HEAD.name
        joblib.dump(bundle, staged)
        check = joblib.load(staged)
        if check["training_digest"] != plan["digest"] or check["pool_used"] != counts.get(plans.POOL, 0):
            raise RuntimeError("保存后核验未通过，保留原模型。")
        if version() != info["base"]:
            raise ValueError("另一次训练已更新模型，未覆盖该版本。")
        if HEAD.exists():
            shutil.copy2(HEAD, folder / "previous.joblib")
        new_version = version(staged)
        staged.replace(HEAD)
        message = f"沿用 {total:,} 条训练结果并更新验证门槛" if recalibrate else f"已训练 {total:,} 条并切换模型"
        progress(100, message + ("，独立测试完成" if metrics else "，无测试数据"),
                 state="done", version=new_version, ended=time())
        if metrics:
            r.save_history(new_version, metrics, test_key, bundle)
    except Exception as exc:
        if info["state"] != "done":
            progress(info["percent"], str(exc) or type(exc).__name__, state="failed", ended=time())
        raise


if __name__ == "__main__":
    worker(sys.argv[1], recalibrate='--recalibrate' in sys.argv[2:])

