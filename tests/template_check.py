"""Check prefill and continuation tokens against the KVPress pipeline, with offline tokenizers."""
import collections
import json
from packed import QWEN, LLAMA, local_model, pack_context, pack_ids, template, ROOT
from transformers import AutoTokenizer


def check(name):
    tok=AutoTokenizer.from_pretrained(local_model(name),local_files_only=True)
    pf,sf=template(tok)
    counts=collections.Counter()
    count=0
    for r in map(json.loads,(ROOT/"data/ruler.jsonl").read_text().splitlines()):
        context=r["context"]
        sep="#"*(len(context)+10)
        render=tok.apply_chat_template([{"role":"user","content":context+sep}],
              tokenize=False,add_generation_prompt=True,enable_thinking=False)
        c,s=render.split(sep)
        ids=pack_ids(c,tok)
        if ids != pf+pack_ids(context,tok): counts[r["task"]]+=1
        assert ids==pf+pack_context(context,tok,pf),r["id"]
        assert pack_ids(r["question"]+s+r["answer_prefix"],tok)==(
            pack_ids(r["question"],tok)+sf+pack_ids(r["answer_prefix"],tok)),r["id"]
        count+=1
    print(name,"checked",count,"adjustments",counts,flush=True)
    assert count==1300


if __name__=="__main__":
    for m in (QWEN,LLAMA):
        check(m)
    print("PASS")

