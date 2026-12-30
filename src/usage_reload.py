"""Read-only cache reload benchmark. Bypass the OS page cache for these files only."""
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from statistics import median
import struct
from time import perf_counter
import zipfile

from usage_report import MODELS, OUT, ARMS, MIB

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".cache/usage"


def tensor_range(data, expected):
    # This benchmark only accepts a single uncompressed BF16 storage with known hash.
    data.seek(0)
    with zipfile.ZipFile(data) as z:
        entries = [v for v in z.infolist() if v.filename.endswith("/data/0")]
        if len(entries) != 1:
            raise ValueError("ambiguous storage")
        item = entries[0]
        if item.compress_type != zipfile.ZIP_STORED or item.file_size != expected:
            raise ValueError("not a contiguous BF16 cache")
        at = item.header_offset
        name, extra = struct.unpack_from("<HH", data, at+26)
        start = at + 30 + name + extra
        if start % 2 or data[at:at+4] != b"PK\x03\x04":
            raise ValueError("unsupported tensor layout")
        return start, start + expected


def read_one(path, arm, spec):
    size = path.stat().st_size
    page = mmap.PAGESIZE
    capacity = ((size + page-1)//page)*page
    with mmap.mmap(-1, capacity) as buf:
        # Regular-file reads from an aligned buffer. The last read is short at EOF.
        start = perf_counter()
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
        try:
            count = os.preadv(fd, [buf], 0)
        finally:
            os.close(fd)
        elapsed = perf_counter() - start
        if count != size:
            raise IOError((str(path), count, size))
        if arm == "full":
            # Zip parsers need the true EOF. Trim the anonymous buffer only.
            buf.resize(size)
            lo, hi = tensor_range(buf, spec["full_bytes"])
            expected = spec["full_sha"]
        else:
            lo, hi = 0, size
            expected = spec["arms"][arm]["sha"]
        digest = sha256(memoryview(buf)[lo:hi]).hexdigest()
        if digest != expected:
            raise ValueError("readback mismatch")
    return dict(bytes=size, payload=hi-lo, sha=digest, read_s=elapsed)


def main():
    if not hasattr(os,"O_DIRECT"):
        raise RuntimeError("Linux direct reads required")
    rows = []
    order = list(ARMS)
    for rep in range(3):
        for model in list(MODELS)[::1 if rep != 1 else -1]:
            spec = json.loads((OUT / f"{model}_build.json").read_text())
            for arm in order[rep:] + order[:rep]:
                path = DATA / model / ("full.pt" if arm == "full" else f"{arm}.dat")
                row = read_one(path, arm, spec)
                rows.append(dict(model=model, arm=arm, rep=rep, **row))
                print(model, arm, rep, row["read_s"], flush=True)
    doc = ["# 本地历史文件读取成本", "",
           "针对本次构建的同一批缓存，每种条件 3 次轮换顺序，逐次核对原始 BF16 张量或压紧载荷的 SHA-256。"
           "使用 Linux O_DIRECT 绕过这几个文件的系统页缓存，不清理系统缓存。设备内部缓存、排队和其他任务仍可影响耗时。"
           "计时覆盖打开、顺序读入一个新分配的对齐缓冲区与关闭。未计首次写入、校验、格式解析、"
           "主机到显卡的传输或模型计算。完整缓存读回仍要求有空间供一次完整推理。", "",
           "|模型|缓存|文件 MiB|读取中位数 s|最小 s|最大 s|",
           "|---|---|---:|---:|---:|---:|"]
    for model, title in MODELS.items():
        for arm in ARMS:
            group = [v for v in rows if v["arm"] == arm and v["model"] == model]
            seconds = [v["read_s"] for v in group]
            doc.append(f"|{title}|{arm}|{group[0]['bytes']/MIB:.2f}|{median(seconds):.3f}|"
                       f"{min(seconds):.3f}|{max(seconds):.3f}|")
    doc.extend(["", "[逐次数据](reload.json) · [实现](../../src/usage_reload.py)", ""])
    (OUT / "reload.json").write_text(json.dumps(rows,indent=2)+"\n")
    (OUT / "reload.md").write_text("\n".join(doc))


if __name__ == "__main__":
    main()
