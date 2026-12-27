"""Fetch pinned public benchmark artifacts, not model files. No auth required."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
REV="e81fc403a50302632134b2a350f0da8ab5bfa6f5"
HF="https://huggingface.co"
REPO="nvidia/kvpress-leaderboard"
MATRIX=ROOT/"third_party"/"leaderboard_extended"/REV
ORIG=ROOT/"third_party"/"leaderboard"
QWEN="Qwen--Qwen3-8B"
LLAMA="meta-llama--Llama-3.1-8B-Instruct"
META="meta-llama--Meta-Llama-3.1-8B-Instruct"
RESOURCES=("config.yaml","metrics.json","predictions.csv")


def experiments():
    """All named non-query-aware branches near 1/20 in the original directory listing."""
    for model in (QWEN,LLAMA):
        for method in ("no_press","RestoreKV","RestoreKV_plus","kvgrad","kvzip","kvzip_plus"):
            repo=META if model==LLAMA and method.startswith("kv") else model
            tails=["0.00"] if method=="no_press" else ["0.94","0.97"] if method.startswith("kv") else ["0.94"]
            for v in tails:yield repo,method,v


def project(info):
    return "benchmark/ruler__4096__"+"__".join(info)


def url(info,kind="tree"):
    return f"{HF}/spaces/{REPO}/{kind}/{REV}/{project(info)}"


def fetch(link):
    if not link.startswith(HF+"/"):raise ValueError("unapproved origin")
    r=subprocess.run(["curl","--fail","--show-error","--silent","--location","--retry","2",
                 "--retry-delay","1","--connect-timeout","12","--max-time","50","--max-filesize","16000000",
                 "--proto","=https",link],stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False,timeout=185)
    if r.returncode:raise OSError(r.returncode,r.stderr.decode()[:256])
    if len(r.stdout)>16000000 or not r.stdout:raise ValueError("unexpected payload")
    return r.stdout


def fingerprint(raw):
    return hashlib.sha256(raw).hexdigest()


def matches(raw,info):
    if len(raw)!=info["size"]:return False
    if "lfs" in info:return fingerprint(raw)==info["lfs"]["oid"]
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw).hexdigest()==info["oid"]


def write(path,blob):
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(blob)
    tmp.replace(path)


def download(spec):
    here=MATRIX/project(spec)
    here.mkdir(exist_ok=True,parents=True)
    listing=here/"index.json"
    if not listing.is_file():
        write(listing,fetch(f"{HF}/api/spaces/{REPO}/tree/{REV}/{project(spec)}"))
    mapping={r["path"]:r for r in json.loads(listing.read_text())}
    files={}
    for name in RESOURCES:
        obj=mapping[project(spec)+"/"+name]
        path=here/name
        old=ORIG/"__".join(spec[1:])/name
        if path.is_file():
            data=path.read_bytes()
        elif spec[0]==QWEN and old.is_file() and matches(old.read_bytes(),obj):
            data=old.read_bytes()
        else:
            data=fetch(url(spec,"resolve" if "lfs" in obj else "raw")+"/"+name)
        if not matches(data,obj):raise ValueError("upstream size or content mismatch "+str(path))
        if not path.is_file():write(path,data)
        files[name]=fingerprint(data)
    return dict(location=project(spec),url=url(spec),files=files,list_sha=fingerprint(listing.read_bytes()))


def main():
    cases=list(experiments())
    base={r["path"] for r in json.loads((ORIG/"tree.json").read_text())}
    assert len(set(cases))==18 and all(project(x) in base for x in cases)
    result={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        fs={pool.submit(download,info):info for info in cases}
        for f in as_completed(fs):
            try:
                data=f.result()
                result[data["location"]]=data
                print("verified",fs[f],flush=True)
            except Exception as e:
                print("problem",fs[f],str(e)[:230],flush=True)
    print("ok",len(result),"/",len(cases))
    if len(result)!=len(cases):raise SystemExit(1)
    write(MATRIX/"manifest.json",(json.dumps(result,indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":main()
