"""Process the pre-registered five transfer documents in reverse order on spare cores.

Uses the exact trial function and protocol. Publish complete staged results only by
create-if-absent hard link. The ordered decoder skips documents already published.
"""
import argparse
import fcntl
import os
from pathlib import Path
from cpu_prefix import enough
from cpu_replay_bank import load
import frequency_geo_decode as geo


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("model",choices=geo.MODELS)
    name=ap.parse_args().model
    dest=geo.RAW
    staging=geo.ROOT/"transfer_stage"/name
    staging.mkdir(parents=True,exist_ok=True)
    with (staging/"worker.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        raw=(geo.ROOT/"protocol.json").read_text()
        plan=geo.protocol()
        geo.require(raw==geo.dump(plan),"protocol changed")
        model=None
        for doc in reversed(plan["transfer"]):
            filename=f"{name}_{doc}.json"
            if any(p.exists() for p in geo.STOP):
                return
            if (dest/filename).exists():
                continue
            # Leave remaining transfer cases to the ordered worker if it has reached that phase.
            if all((dest/f"{name}_{x}.json").exists() for x in plan["cases"]):
                return
            enough()
            if model is None:
                model,tok=load(name)
            geo.RAW=staging
            geo.run(name,tok,model,doc,plan,geo.sha(raw.encode()))
            if all((dest/f"{name}_{x}.json").exists() for x in plan["cases"]):
                print("ordered worker moved to transfer stage; staged result not used",flush=True)
                return
            os.link(staging/filename,dest/filename)
            print("published",doc,flush=True)


if __name__=="__main__":
    main()
