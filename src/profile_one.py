"""Serial one-method, one-document profile, independent of the shared batch benchmark."""

import argparse
import csv
import fcntl
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
from collections import deque

from report import METHOD, ROOT, table
from gpu_watch import yield_if_shared, exclusive_load

LOG = logging.getLogger("profile_one")
QWEN = "Qwen3-8B"
LLAMA = "Meta-Llama-3.1-8B-Instruct"
METRICS = (
    "kv_mib",
    "peak_mb",
    "peak_extra_mib",
    "prefill_ms",
    "compress_ms",
    "pack_batch_ms",
    "first_batch_ms",
    "ttft_ms",
    "tpot_ms",
    "decode_tok_s",
    "wall_ms",
    "n_gen",
)


def samples():
    first = {}
    warm = None
    with (ROOT / "data/ruler.jsonl").open() as f:
        for s in f:
            row = json.loads(s)
            if row["split"] != "dev":
                continue
            if row["task"] in first and warm is None:
                warm = row
            first.setdefault(row["task"], row)
    if len(first) != 13 or warm is None:
        raise ValueError("RULER requires 13 tasks and one extra development example")
    return list(first.values()), {**warm, "max_new": 8}


def plan(rows):
    # Rotate starting method to limit the dependence of a method's time on run order.
    methods = list(METHOD)
    for i, row in enumerate(rows):
        order = methods[i % len(methods) :] + methods[: i % len(methods)]
        for m in order:
            yield row, m, f"{row['id']}__{m}"


def parse_status(line):
    fields = [x.strip() for x in line.strip().split(",")]
    if len(fields) < 3 or not fields[0].startswith("GPU-"):
        return None
    try:
        temp, sm = int(fields[1]), int(fields[2])
    except ValueError:
        return None
    flags = [x.lower() for x in fields[3:]]
    hot = True if "active" in flags else (False if flags == ["not active"] * 2 else None)
    return fields[0], temp, sm, hot


class Monitor:
    """Sample hardware and software thermal-slowdown flags, not clock-based guesses."""

    def __init__(self, device):
        self.device = device
        self.history = deque(maxlen=3600)
        self.process = None

    def __enter__(self):
        for prefix in ("clocks_event_reasons", "clocks_throttle_reasons", None):
            fields = ["uuid", "temperature.gpu", "clocks.sm"]
            if prefix:
                fields.extend([prefix + ".sw_thermal_slowdown", prefix + ".hw_thermal_slowdown"])
            cmd = [
                "nvidia-smi",
                "-i",
                self.device,
                "--query-gpu=" + ",".join(fields),
                "--format=csv,noheader,nounits",
            ]
            answer = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            initial = parse_status(answer.stdout)
            if not answer.returncode and initial:
                break
        else:
            raise RuntimeError("Cannot determine physical device or temperature via nvidia-smi")
        self.uuid = initial[0]
        self.history.append((time.monotonic(), *initial[1:]))
        self.process = subprocess.Popen(
            ["stdbuf", "-oL", *cmd, "--loop-ms=500"], stdout=subprocess.PIPE, text=True
        )
        self.thread = threading.Thread(target=self.collect, daemon=True)
        self.thread.start()
        return self

    def collect(self):
        for line in self.process.stdout:
            status = parse_status(line)
            if status and status[0] == self.uuid:
                self.history.append((time.monotonic(), *status[1:]))

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=5)
        self.process.stdout.close()

    def cool(self):
        for i in range(6):
            if (ROOT / "PAUSE").exists():
                raise SystemExit(0)
            yield_if_shared()
            when, temp, _, _ = self.history[-1]
            if time.monotonic() - when > 15:
                raise RuntimeError("Lost nvidia-smi telemetry")
            # Honor the same document-start ceiling as the accuracy workers.
            # Every measurement also retains the driver's thermal slowdown flags.
            if temp < 82:
                return
            if i == 0:
                LOG.info("Cooling at %d C", temp)
            if i == 5 or (i >= 2 and temp >= 83):
                LOG.info("Release model for cooling at %d C", temp)
                raise SystemExit(75)
            time.sleep(4)

    def window(self, start, end):
        obs = [row for row in self.history.copy() if start <= row[0] <= end]
        flags = [r[3] for r in obs]
        return {
            "telemetry_n": len(obs),
            "temp_max_c": max((r[1] for r in obs), default=None),
            "sm_min_mhz": min((r[2] for r in obs), default=None),
            "sm_median_mhz": statistics.median(r[2] for r in obs) if obs else None,
            "thermal": "yes" if any(flags) else ("unknown" if not obs or None in flags else "no"),
        }


def measure(engine, monitor, row, method, mask):
    import torch

    if (ROOT / "PAUSE").exists():
        raise SystemExit(0)
    monitor.cool()
    keep = 1.0 if method == "full" else 0.05
    entry_c = monitor.history[-1][1]
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated() / 2**20
    start = time.monotonic()
    (r,) = engine.run([row], [method], [keep], mask)
    torch.cuda.synchronize()
    end = time.monotonic()
    yield_if_shared()
    if (r["method"], r["batch"], r["id"], r["keep"]) != (method, 1, row["id"], keep):
        raise RuntimeError("Single-method profile branch mismatch")
    r.update(monitor.window(start, end))
    r["temp_entry_c"] = entry_c
    if r["n_gen"] <= 1:
        r["tpot_ms"] = None
    r.update(
        timing="single",
        gpu_uuid=monitor.uuid,
        wall_ms=(end - start) * 1000,
        baseline_mib=base,
        peak_extra_mib=r["peak_mb"] - base,
        kv_mib=r["kv_bytes"] / 2**20,
        decode_tok_s=1000 / r["tpot_ms"] if r["tpot_ms"] else None,
    )
    return r


def write_text(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else v for k, v in r.items()}
            )
    tmp.replace(path)


def summarize(rows):
    summary = []
    for m in METHOD:
        subset = [r for r in rows if r["method"] == m]
        if not subset:
            continue
        record = {
            "method": m,
            "keep": subset[0]["keep"],
            "n": len(subset),
            "thermal_yes": sum(r["thermal"] == "yes" for r in subset),
            "thermal_unknown": sum(r["thermal"] == "unknown" for r in subset),
            "max_peak_mib": max(r["peak_mb"] for r in subset),
        }
        for k in METRICS:
            data = [r[k] for r in subset if r.get(k) is not None]
            record[k + "_med"] = statistics.median(data) if data else None
        summary.append(record)
    return summary


def display(v):
    return "—" if v is None else f"{v:.2f}"


def render(out, model, records):
    rows = list(records.values())
    summary = summarize(rows)
    write_csv(out / "profile.csv", rows)
    write_csv(out / "summary.csv", summary)
    complete = sum(
        {r["method"] for r in rows if r["task"] == task} == set(METHOD) for task in {r["task"] for r in rows}
    )
    lines = [
        "# 单方法独立计时",
        "",
        (
            f"{model} · {rows[0]['gpu'] if rows else '等待数据'} · 完成 {len(rows)}/{13 * len(METHOD)} 次，"
            f"{complete}/13 个子任务已测完所有方法。"
        ),
        "",
        "[逐次记录](profile.csv) · [方法汇总](summary.csv) · [运行日志](run.log)",
        "[按提问次数估算复用开销](reuse.md)",
        "",
        (
            "每个 RULER 子任务仅取开发集首例，每格单次测量，不作质量排名。除完整缓存外均保留 5%。"
            "每次启动对待测方法使用同一个额外样本各预热一次，预热限 512 个正文、8 个自问答和 8 个回答 token。"
            "正式计时使用完整输入和正常生成上限。"
            "模型与恢复适配器常驻，每次独立预填、压缩、打包和生成。不同任务轮换测量顺序。"
        ),
        "",
        "## 独立请求各阶段的中位数",
        "",
        (
            "时间单位为毫秒。首 token 耗时 TTFT 为四个阶段耗时之和的中位数，未计模型加载、分词、"
            "结果写盘等流程。运行总耗时另见逐次记录的 wall_ms。各列分别取中位数，列之间不能直接相加。"
        ),
        "",
    ]
    table(
        lines,
        ["方法", "样本", "预填", "压缩", "打包", "生成首 token", "TTFT", "TPOT", "解码 token/s"],
        (
            (
                METHOD[r["method"]],
                r["n"],
                *[
                    display(r[k + "_med"])
                    for k in (
                        "prefill_ms",
                        "compress_ms",
                        "pack_batch_ms",
                        "first_batch_ms",
                        "ttft_ms",
                        "tpot_ms",
                        "decode_tok_s",
                    )
                ],
            )
            for r in summary
        ),
    )
    lines += [
        "## 显存与温度",
        "",
        (
            "KV 列只计保留的键值张量，含恢复槽。整次峰值为 PyTorch 活跃分配显存，"
            "包含常驻权重与临时张量。增量为峰值减请求开始时常驻分配。单位均为 MiB。"
            "每 500 毫秒采样驱动的软硬件热降频标志，出现一次 Active 即记为检出。"
            "未检出仍可能漏过短时事件，驱动不支持或无采样记为未知。"
        ),
        "",
    ]
    table(
        lines,
        ["方法", "KV 中位", "峰值中位", "峰值最大", "增量中位", "降频次数/未知次数"],
        (
            (
                METHOD[r["method"]],
                *[display(r[k]) for k in ("kv_mib_med", "peak_mb_med", "max_peak_mib", "peak_extra_mib_med")],
                f"{r['thermal_yes']}/{r['thermal_unknown']}",
            )
            for r in summary
        ),
    )
    lines += [
        (
            "TPOT 仅对生成至少两个 token 的请求计算。解码 token/s 为逐次 TPOT 倒数乘 1000 的中位数。"
            "这些数值受生成长度、显卡负载和温度影响，不能外推到并发服务。"
        )
    ]
    write_text(out / "report.md", "\n".join(lines) + "\n")
    import reuse
    reuse.report(out,rows)


def warm_once(engine, monitor, warm, method, mask):
    import attic
    from packed import pack_context

    doc = pack_context(warm["context"], engine.tok, engine.prefix)[:512]
    original = attic.QA_LIMIT
    try:
        attic.QA_LIMIT = 8
        measure(engine, monitor, {**warm, "doc_ids":doc}, method, mask)
    finally:
        attic.QA_LIMIT = original


def run(args, out):
    rows, warm = samples()
    records = {}
    pending = []
    for row, method, tag in plan(rows):
        file = out / "records" / (tag + ".json")
        if not file.exists():
            pending.append((row, method, tag))
            continue
        item = json.loads(file.read_text())
        if (item["model"], item["id"], item["method"], item["timing"], item["batch"]) != (
            args.model,
            row["id"],
            method,
            "single",
            1,
        ):
            raise ValueError(f"Incompatible profile record {file}")
        records[tag] = item
    if args.report_only or not pending:
        render(out, args.model, records)
        return
    # Match run.sh's device order, offline loading and vendored dependencies.
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    sys.path[1:1] = [str(ROOT / "third_party" / sub) for sub in ("kvpress", "restore_pkgs", "data_pkgs")]
    import torch

    from experiment import Engine

    device = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not device or "," in device or torch.cuda.device_count() != 1:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to exactly one GPU")
    with Monitor(device) as monitor:
        if any(
            x["gpu_uuid"] != monitor.uuid or x["grad_impl"] != os.getenv("FAST_GRAD", "0")
            for x in records.values()
        ):
            raise ValueError("Use the existing GPU and gradient backend or supply a new --tag")
        LOG.info("Starting %s on %s with %d completed cases", args.model, monitor.uuid, len(records))
        with exclusive_load():
            engine = Engine(args.model)
        warmed = set()
        for i, (row, method, tag) in enumerate(pending, 1):
            if args.limit and i > args.limit:
                break
            if method not in warmed:
                LOG.info("Warm-up %s %s", warm["id"], method)
                warm_once(engine, monitor, warm, method, out / "masks" / "warmup.npz")
                warmed.add(method)
            r = measure(engine, monitor, row, method, out / "masks" / (tag + ".npz"))
            write_text(
                out / "records" / (tag + ".json"), json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
            )
            records[tag] = r
            LOG.info(
                "%d/%d %s TTFT %.1f ms, KV %.1f MiB, thermal %s",
                len(records),
                len(rows) * len(METHOD),
                tag,
                r["ttft_ms"],
                r["kv_mib"],
                r["thermal"],
            )
            render(out, args.model, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[QWEN, LLAMA], default=QWEN)
    parser.add_argument("--tag", default="", help="New profile suffix for a different device or implementation")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if "/" in args.tag or args.limit < 0:
        parser.error("Invalid tag or limit")
    out = ROOT / "results/profile" / (args.model + ("-" + args.tag if args.tag else ""))
    for sub in ("masks", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        logging.basicConfig(
            level=logging.WARNING,
            format="%(asctime)s %(message)s",
            handlers=[logging.StreamHandler(), logging.FileHandler(out / "run.log")],
        )
        LOG.setLevel(logging.INFO)
        try:
            run(args, out)
        except Exception:
            LOG.exception("Profile interrupted. Restart with the same options to resume.")
            raise


if __name__ == "__main__":
    main()
