"Sayaç-TR | 08 | Online GRPO from the NF4 adapter"
import io
from collections import Counter
import hashlib
import json
import math
import random
import re
import tempfile
import time
import zipfile
from pathlib import Path
from statistics import mean
from importlib.metadata import version

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
# Keep the original Turkish instruction. Python executes a closed set of commands.
RULE = ("Metindeki sayıları görünme sırasıyla 1, 2, 3, 4 diye numaralandır. Tek komut yaz. "
        "F12 ilk değer 1, son değer 2. F21 ilk değer 2, son değer 1. Düşüşte de yönü koru. "
        "Çarpan 3. sayıysa M12 veya M21. Bir devir ve kapasite 3. sayıysa R12 veya R21. "
        "İkinci dilim varsa D12 veya D21, ikinci çift daima 3 ve 4. "
        "Onaylı düzeltme varsa C13 veya C23, ilk endeksi ve düzeltilmiş sonu seç. "
        "Okunamayan değer için EKSIK, çelişki için CELISKI. Açıklama veya sonuç yazma.")

def numbers(text):
    return re.findall(r"[0-9]+(?:,[0-9]{1,3})?",text)

def wh(x):
    a,_,b=x.partition(",")
    return int(a)*1000+int(b.ljust(3,"0"))

def execute(text, command):
    op=command.strip()
    vals=numbers(text)
    n=len(vals)
    if op=="EKSIK" and n==1: return "KONTROL=EKSIK"
    if op=="CELISKI" and n==3: return "KONTROL=CELISKI"
    if not re.fullmatch(r"(?:[FMRD](?:12|21)|C[12]3)",op):return ""
    if n!={"F":2,"M":3,"R":3,"C":3,"D":4}[op[0]]:return ""
    v=list(map(wh,vals))
    start,end=v[int(op[1])-1],v[int(op[2])-1]
    delta=end-start
    if op[0]=="R":
        if v[2]<=max(start,end):return ""
        delta+=v[2]
    if delta<0:return "KONTROL=AZALMA"
    if op[0]=="M":
        if "," in vals[2] or int(vals[2])<=0:return ""
        delta*=int(vals[2])
    if op[0]=="D":
        if v[3]<v[2]:return ""
        delta+=v[3]-v[2]
    out=f"WH={delta}"
    return out if parse(out) else ""

def supervised_target(r):
    # Derive targets only for supervised training records.
    if not r["uid"].startswith("train-"):raise ValueError("Training records only.")
    kind=r["kind"]
    choices={"eksik":["EKSIK"],"celiski":["CELISKI"],"carpan":["M12","M21"],
             "dilim":["D12","D21"],"duzeltme":["C13","C23"],"devir":["R12","R21"]}
    matches=[op for op in choices.get(kind,["F12","F21"]) if execute(r["text"],op)==r["gold"]]
    if len(matches)!=1:raise ValueError("Could not infer a unique training command")
    return matches[0]

# Alternate wording of the eight training templates with the closing reading first.
# Keep the third and fourth values and the remaining sentences in place.
MIRRORS = [
    ("İlk {a}, son {b}.", "Son {b}, ilk {a}."),
    ("Önceki endeks {a}. Yeni endeks {b}.", "Yeni endeks {b}. Önceki endeks {a}."),
    ("Başta {a} okudum, şimdi {b} okuyorum.", "Şimdi {b} okuyorum, başta {a} okudum."),
    ("Dönem başı {a} ve dönem sonu {b}.", "Dönem sonu {b} ve dönem başı {a}."),
    ("Eski kayıt {a}, güncel kayıt {b}.", "Güncel kayıt {b}, eski kayıt {a}."),
    ("Sayaç {a} gösteriyordu, artık {b} gösteriyor.", "Sayaç artık {b} gösteriyor, önce {a} gösteriyordu."),
    ("Açılış {a}. Kapanış {b}.", "Kapanış {b}. Açılış {a}."),
    ("Önce {a} kaydedildi. Ardından {b} kaydedildi.", "Son olarak {b} kaydedildi. Önce {a} kaydedildi."),
]
FLIP = {"F12":"F21","M12":"M21","R12":"R21","D12":"D21","C13":"C23"}

def mirror_train(r):
    # Preserve the target, record ID and reading values.
    before=supervised_target(r)
    if before not in FLIP: raise ValueError("Cannot reverse this record.")
    prefix="Birinci dilim. " if r["kind"]=="dilim" else ""
    t=r["text"].removeprefix(prefix)
    a,b,*other=numbers(t)
    for first,second in MIRRORS:
        original=first.format(a=a,b=b)
        if t.startswith(original):
            new=prefix+second.format(a=a,b=b)+t[len(original):]
            row=dict(r,text=new)
            if numbers(new)!=[b,a,*other] or supervised_target(row)!=FLIP[before]:
                raise ValueError("Inconsistent transformation.")
            return row
    raise ValueError("Unrecognized training template.")

def balance_train(rows):
    # Reverse 24 records per block of 80 to balance order at steps 10 and 40.
    if len(rows)!=320: raise ValueError("Expected 320 training records.")
    rng=random.Random(42)
    out=[]
    for start in range(0,320,80):
        block=rows[start:start+80]
        orig=[supervised_target(r) for r in block]
        changed=set()
        for label,n in [("F12",8),("M12",4),("R12",4),("D12",4),("C13",4)]:
            changed.update(rng.sample([i for i,v in enumerate(orig) if v==label],n))
        altered=[mirror_train(r) if i in changed else dict(r) for i,r in enumerate(block)]
        counts=Counter(map(supervised_target,altered))
        if any(counts[x]!=counts[y] for x,y in FLIP.items()) or len(changed)!=24:
            raise ValueError("Unexpected ratio of opening to closing readings.")
        out.extend(altered)
    if len({r["text"] for r in out})!=320: raise ValueError("Duplicate training prompt.")
    return out

def training_audit(source,rows):
    def digest(items):
        return hashlib.sha256(json.dumps(items,sort_keys=True,ensure_ascii=False,
                              separators=(",",":")).encode("utf-8")).hexdigest()
    ids=[r["uid"] for s,r in zip(source,rows,strict=True) if s["text"]!=r["text"]]
    return dict(method="mirror_train_v1",seed=42,changed_count=len(ids),changed_uids=ids,
                labels_before=dict(Counter(map(supervised_target,source))),
                labels_after=dict(Counter(map(supervised_target,rows))),
                source_train_sha256=digest(source),effective_train_sha256=digest(rows))

def order_audit(rows,records):
    # For reporting after inference only. Labels stay out of the prompt.
    groups={k:{"n":0,"correct":0} for k in ("start_first","end_first","no_order")}
    for row,line in zip(rows,records,strict=True):
        if row["kind"] in {"eksik","celiski"}: key="no_order"
        else:
            prefix={"carpan":"M","devir":"R","duzeltme":"C","dilim":"D"}.get(row["kind"],"F")
            cmd=prefix+("13" if prefix=="C" else "12")
            match=[k for k,c in [("start_first",cmd),("end_first",FLIP[cmd])]
                   if execute(row["text"],c)==row["gold"]]
            if len(match)!=1: raise ValueError("Failed to check reading order.")
            key=match[0]
        groups[key]["n"]+=1
        groups[key]["correct"]+=int(line["correct"])
    return groups


def evaluate_routes(rows,outputs):
    pred=[execute(r["text"],s) for r,s in zip(rows,outputs,strict=True)]
    rec=record(rows,pred)
    for line,s in zip(rec,outputs):line["command"]=s
    return rec,assess(rows,pred)

def parse(s):
    s=s.strip()
    if re.fullmatch(r'WH=(0|[1-9][0-9]{0,11})|KONTROL=(EKSIK|AZALMA|CELISKI)',s):return s

def stats(rows,preds):
    assert len(rows)==len(preds) and rows
    pairs=[(r['gold'],parse(p)) for r,p in zip(rows,preds)]
    e=[abs(int(g[3:])-int(v[3:])) for g,v in pairs if v and v.startswith('WH=') and g.startswith('WH=')]
    risky=[bool(v and v.startswith('WH=')) for g,v in pairs if g.startswith('K')]
    return dict(n=len(rows),em=mean(int(g==v) for g,v in pairs),valid=mean(int(v is not None) for g,v in pairs),
                false_auto=mean(risky) if risky else None,mae_wh=mean(e) if e else None,n_mae=len(e),
                by_kind={k:mean(int(g==v) for r,(g,v) in zip(rows,pairs) if r['kind']==k) for k in sorted({r['kind'] for r in rows})})


def read_input(path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    for field in ["DATA_SHA","MODEL_SHA"]:
        if not re.fullmatch(r"[a-f0-9]{40}", obj[field]):
            raise ValueError(f"{field} requires the full revision hash from step 5.")
    seen=set()
    for key,n in [("train",16),("validation",32)]:
        if len(obj[key]) != n:
            raise ValueError(f"{key} requires {n} records.")
        for r in obj[key]:
            if (not r["uid"].startswith(key+"-") or r["text"] in seen
                    or not r["text"].strip() or parse(r["gold"])!=r["gold"]):
                raise ValueError("Invalid record or split. Regenerate pilot.json in Colab.")
            seen.add(r["text"])
    return obj

def record(rows,preds):
    return [dict(uid=r["uid"],kind=r["kind"],question=r["text"],expected=r["gold"],
                 prediction=s,correct=parse(s)==r["gold"]) for r,s in zip(rows,preds,strict=True)]

def bundle(report, raw, adapter=None):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as out:
        out.writestr("metrics.json",json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))
        for key,items in raw.items():
            out.writestr(key+".jsonl","".join(json.dumps(x,ensure_ascii=False)+"\n" for x in items))
        if adapter:
            for p in Path(adapter).rglob("*"):
                if p.is_file():
                    out.write(p,"adapter/"+p.relative_to(adapter).as_posix())
    return buf.getvalue()


def load_sft(path):
    old=read_input(path/"pilot.json")
    raw=(path/"sft40.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!="1cd0a9ce9ccc80807746bc32612ce1e7822d7bd4b242c2d1cbded45fc1b67119":
        # The Hub may normalize newlines in text files.
        if hashlib.sha256(raw.replace(b"\r\n",b"\n")).hexdigest()!="1cd0a9ce9ccc80807746bc32612ce1e7822d7bd4b242c2d1cbded45fc1b67119":
            raise ValueError("Restore sft40.json from the release package.")
    extra=json.loads(raw)
    fields=("uid","kind","text","gold")
    compact={s:[{k:r[k] for k in fields} for r in old[s]] for s in ("train","validation")}
    fingerprint=hashlib.sha256(json.dumps(compact,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if fingerprint!="779a018778ee28d621fa4bc98ea0bcc8ada1e36b89e89d14df67da846fe2833a":
        raise ValueError("The sample differs from the original pilot. Keep the original file.")
    rows=extra["train"]+extra["validation"]+old["validation"]
    assert len({r["text"] for r in rows})==len({r["uid"] for r in rows})==452
    assert all(parse(r["gold"])==r["gold"] for r in rows)
    assert all(len(Counter(r["kind"] for r in extra[k]))==10 and
               set(Counter(r["kind"] for r in extra[k]).values())=={n}
               for k,n in (("train",32),("validation",10)))
    return dict(train=extra["train"],validation=old["validation"]+extra["validation"],
                DATA_SHA=old["DATA_SHA"],MODEL_SHA=old["MODEL_SHA"],
                subset_sha256=hashlib.sha256(raw).hexdigest())

def assess(rows,preds):
    res=stats(rows,preds)
    pairs=[(r["gold"],parse(y)) for r,y in zip(rows,preds,strict=True)]
    res["correct_count"]=sum(v==g for g,v in pairs)
    res["valid_count"]=sum(v is not None for g,v in pairs)
    res["invalid_count"]=len(rows)-res["valid_count"]
    for key,prefix in (("numeric","WH="),("review","KONTROL=")):
        choices=[(g,v) for g,v in pairs if g.startswith(prefix)]
        res[key+"_n"]=len(choices)
        res[key+"_correct"]=sum(g==v for g,v in choices)
        res[key+"_invalid"]=sum(v is None for g,v in choices)
    return res

PRIOR_EFFECTIVE_SHA="e336a9436ce3e3364065c00288910306147ca25bf6c06fdee83022bda55eda73"

def check(condition,message):
    if not condition: raise ValueError(message)

def paired_questions(rows):
    # Reverse the first two sentences on 80 validation questions about order.
    # Keep the amounts and target fixed and change the order of the readings.
    pairs=[]
    for row in rows:
        if row["kind"] in {"eksik","celiski"}: continue
        prefix="Birinci dilim. " if row["kind"]=="dilim" else ""
        body=row["text"].removeprefix(prefix)
        a,b,rest=body.split(".",2)
        text=prefix+b.strip()+". "+a.strip()+"."+rest
        v=numbers(row["text"])
        check(numbers(text)==[v[1],v[0],*v[2:]],"Could not reverse the sentences.")
        pairs.append(dict(row,uid="swap-"+row["uid"],text=text,pair_uid=row["uid"]))
    check(len(pairs)==80,"Expected 80 paired questions.")
    return pairs

def load_repeat(root):
    obj=load_sft(root)
    before=obj["train"]
    rows=balance_train(before)
    audit=training_audit(before,rows)
    check(audit["effective_train_sha256"]==PRIOR_EFFECTIVE_SHA,"Training digest differs from experiment 04.")
    check(all(x["uid"].startswith("validation-") for x in obj["validation"]),"Invalid validation ID.")
    swaps=paired_questions(obj["validation"][32:])
    all_rows=rows+obj["validation"]+swaps
    for field in ("uid","text"):
        check(len({x[field] for x in all_rows})==len(all_rows),"Duplicate question or ID.")
    obj.update(train=rows,swaps=swaps,audit=audit)
    return obj

PREF_SHA="42fd407944742918068779a5856995f4c892d28d60c4ecbad4cd6affaea49f0d"
EXPECTED={
 "adapter_config.json":(1026,"dd1efa388e0825e3fc921f57adea6304dd0b67284a7508cfa6d5bc07d7d48f88"),
 "adapter_model.safetensors":(2175168,"77b796e582fd95ac68e6ddbd16dec21ac85b905ab93969c3023661e73146eb84")}
KL=0.02
LR=5e-6
BATCH=8
GROUP=4
MICRO=8

def read_checkpoint(path):
    # Read only the two expected files and never extract archive paths.
    check(path and Path(path).is_file(),"Choose the combined experiment 06 ZIP first.")
    check(Path(path).stat().st_size<12000000,"Select the experiment 06 results.")
    content={}
    with zipfile.ZipFile(path) as archive:
        names=archive.namelist()
        for name,(size,digest) in EXPECTED.items():
            key="nf4/adapter/"+name
            check(names.count(key)==1 and archive.getinfo(key).file_size==size,
                  "NF4 adapter missing. Choose the combined experiment 06 ZIP.")
            buf=archive.read(key)
            check(hashlib.sha256(buf).hexdigest()==digest,"Unexpected NF4 adapter digest.")
            content[name]=buf
    return content

def read_pairs(root,data):
    buf=(root/"tercih256.json").read_bytes().replace(b"\r\n",b"\n")
    check(hashlib.sha256(buf).hexdigest()==PREF_SHA,"Unexpected preference data digest.")
    rows=json.loads(buf)["pairs"]
    seen={r["text"] for r in data["train"]+data["validation"]+data["swaps"]}
    ids={r["uid"] for r in data["train"]}
    check(len(rows)==256==len({r["pair_id"] for r in rows}),"Expected 256 preference pairs.")
    for r in rows:
        check(r["source_uid"].startswith("train-") and r["source_uid"] not in ids,"Repeated training ID.")
        check(r["text"] not in seen,"Overlapping splits.")
        seen.add(r["text"])
        check(execute(r["text"],r["chosen"])==r["gold"]!=execute(r["text"],r["rejected"]),
              "Inconsistent preference labels.")
    return rows

def reward_result(command,gold,text,finished):
    # Reject unfinished training completions and those containing special tokens.
    if not finished:return -0.5,"invalid",""
    result=execute(text,command)
    if result==gold:return 1.0,"exact",result
    if not result:return -0.5,"invalid",""
    if gold.startswith("KONTROL=") and result.startswith("WH="):
        return -1.0,"false_auto",result
    return 0.0,"other",result

def advantages(rewards):
    mu=mean(rewards)
    sd=math.sqrt(mean([(v-mu)**2 for v in rewards]))
    return [(r-mu)/(sd+1e-4) for r in rewards],sd

def trim(ids,eos):
    if eos in ids:return ids[:ids.index(eos)+1],True
    return ids,False

def prepare_inputs(inputs,pad):
    # Left-pad prompts and right-pad completions. The first
    # answer token is predicted at the last real prompt position.
    qmax=max(len(q) for q,a in inputs)
    tmax=max(len(a) for q,a in inputs)
    ids=[];attention=[];targets=[];valid=[]
    for q,a in inputs:
        check(q and a,"Empty prompt or answer.")
        left=qmax-len(q);right=tmax-len(a)
        tgt=a+[pad]*right
        use=[1]*len(a)+[0]*right
        ids.append([pad]*left+q+tgt[:-1])
        attention.append([0]*left+[1]*len(q)+use[:-1])
        targets.append(tgt);valid.append(use)
    return ids,attention,targets,valid

def table_rows(report):
    rows=[]
    for name,s in report["evaluation"].items():
        b=s["balanced100"]
        rows.append([name,b["correct_count"],s["pairs80"]["both"],b["false_auto_count"],
                     b["numeric_correct"],b["review_correct"],b["invalid_count"],s["pilot32"]["correct_count"]])
    return rows

def views(report):
    scores=table_rows(report)
    x,y=scores[0],scores[-1]
    status="Starting metrics match experiment 06." if x[1:4]==[77,44,4] else "Starting metrics differ. Use the first row of this run as the baseline."
    n=report["training"]["active_groups"]
    return (status+f" **Change from baseline** · Exact matches {y[1]-x[1]:+d}, both orders {y[2]-x[2]:+d}, "
            f"false automation {y[3]-x[3]:+d}. Groups with varied rewards {n}/{report['training']['groups']}.")

def matched_report(records,swapped):
    originals={r["uid"]:r for r in records}
    result={"n":len(swapped),"both":0,"original_only":0,"swap_only":0,"neither":0,
            "same_command":0}
    for row in swapped:
        root=originals[row["pair_uid"]]
        check(root["expected"]==row["expected"],"The paired validation target has changed.")
        key={(True,True):"both",(True,False):"original_only",
             (False,True):"swap_only",(False,False):"neither"}[root["correct"],row["correct"]]
        result[key]+=1
        result["same_command"]+=int(root["command"].strip()==row["command"].strip())
    return result

def evaluate_stage(data,outputs,swapped_outputs):
    rows=data["validation"]
    pilot,p=evaluate_routes(rows[:32],outputs[:32])
    core,b=evaluate_routes(rows[32:],outputs[32:])
    swap,w=evaluate_routes(data["swaps"],swapped_outputs)
    for r,s in zip(swap,data["swaps"],strict=True):
        r["pair_uid"]=s["pair_uid"]
    orders=order_audit(rows[32:],core)
    pairs=matched_report(core,swap)
    b["false_auto_count"]=sum(r["expected"].startswith("KONTROL=") and
                             r["prediction"].startswith("WH=") for r in core)
    return ({"pilot32":p,"balanced100":b,"direction":orders,"swap80":w,
             "pairs80":pairs},pilot+core,swap)

if __name__ == "__main__":
    import spaces
    import gradio as gr
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    # Load the model at the full commit hash.
    data=load_repeat(Path(__file__).parent)
    rev=data["MODEL_SHA"]
    tok=AutoTokenizer.from_pretrained(BASE,revision=rev,trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    tok.padding_side="left"
    def text(r):
        return tok.apply_chat_template([dict(role="user",content=RULE+"\n"+r["text"])],
            add_generation_prompt=True,tokenize=False)
    prompts=[text(r) for r in data["validation"]]
    swap_prompts=[text(r) for r in data["swaps"]]
    # Keep only the question, ID and reference outcome from the earlier pairs.
    questions=[{k:r[k] for k in ("pair_id","kind","text","gold")}
               for r in read_pairs(Path(__file__).parent,data)]
    training_prompts=[text(r) for r in questions]
    encoded=[tok.encode(t,add_special_tokens=False) for t in training_prompts]
    special=set(tok.all_special_ids)
    check(max(map(len,encoded))+12<=384,"Prompt too long.")
    # Cache the weights. Only the active model goes to the GPU.
    snapshot_download(repo_id=BASE,revision=rev,
         allow_patterns=["*.safetensors","*.json","*.txt","*.jinja","*.model"])
    @torch.inference_mode()
    def generate(model, items):
        count=len(items)
        model.eval()
        texts=[]
        for i in range(0,count,8):
            x=tok(items[i:min(i+8,count)],padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
            y=model.generate(**x,do_sample=False,max_new_tokens=12,pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id,use_cache=True)
            texts+=tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        return texts

    def load_model(local):
        mode="nf4"
        from peft import PeftModel,prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig
        args=dict(revision=rev,local_files_only=True,dtype=torch.bfloat16,
                  use_safetensors=True,trust_remote_code=False,attn_implementation="eager")
        if mode=="nf4":
            args.update(device_map={"":0},quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        core=AutoModelForCausalLM.from_pretrained(BASE,**args)
        if mode=="bf16":core.to("cuda")
        layers=[v for v in core.modules() if v.__class__.__name__=="Linear4bit"]
        if mode=="nf4":
            check(getattr(core,"is_loaded_in_4bit",False) and layers,"Failed to verify four-bit loading.")
            for layer in layers:
                q=getattr(layer.weight,"quant_state",None)
                check(q is not None and q.quant_type=="nf4" and getattr(q,"nested",False),
                      "NF4 or double quantization is disabled.")
            # PEFT may upcast embeddings to FP32. Restore the original types
            # of the frozen floating point weights to make both branches comparable.
            original={n:p.dtype for n,p in core.named_parameters() if p.is_floating_point()}
            core=prepare_model_for_kbit_training(core,use_gradient_checkpointing=False)
            with torch.no_grad():
                for n,p in core.named_parameters():
                    if n in original and p.dtype!=original[n]:
                        p.data=p.data.to(dtype=original[n])
        else:
            check(not layers and not getattr(core,"is_loaded_in_4bit",False),"Unexpected BF16 loading mode.")
        check(all(p.device.type=="cuda" for p in core.parameters()),"Found weights on CPU.")
        core.requires_grad_(False)
        core.eval()
        torch.manual_seed(42)
        net=PeftModel.from_pretrained(core,str(local),is_trainable=True,local_files_only=True)
        named=[(n,p) for n,p in net.named_parameters() if p.requires_grad]
        check(len(layers)==168,"Unexpected NF4 layer count.")
        check(all("lora_" in n for n,p in named),"Freeze the base model.")
        check(sum(p.numel() for n,p in named)==540672,"Unexpected number of trainable parameters.")
        sha=hashlib.sha256()
        for n,p in named:
            sha.update(n.encode())
            sha.update(p.detach().float().cpu().contiguous().numpy().tobytes())
        return net,[p for n,p in named],len(layers),sha.hexdigest()

    @torch.no_grad()
    def rollout(model,first):
        model.eval()
        texts=training_prompts[first:first+BATCH]
        enc=tok(texts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        # Sample at temperature 1 without top-k or top-p filtering. Use only
        # tokens sampled through the first EOS. Never append the reference answer.
        seq=model.generate(**enc,do_sample=True,temperature=1.0,top_k=0,top_p=1.0,
             num_return_sequences=GROUP,num_beams=1,repetition_penalty=1.0,
             max_new_tokens=12,min_new_tokens=0,pad_token_id=tok.pad_token_id,
             eos_token_id=tok.eos_token_id,use_cache=True,return_dict_in_generate=False)
        gen=seq[:,enc.input_ids.shape[1]:].tolist()
        check(len(gen)==BATCH*GROUP,"Unexpected sample count.")
        batch=[];groups=[]
        for i in range(BATCH):
            row=questions[first+i]
            sample_rows=[]
            for ids in gen[i*GROUP:(i+1)*GROUP]:
                toks,stopped=trim(ids,tok.eos_token_id)
                clean=toks[:-1] if stopped else toks
                command=tok.decode(clean,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                finished=stopped and not any(t in special for t in clean)
                score,kind,pred=reward_result(command,row["gold"],row["text"],finished)
                sample_rows.append(dict(ids=toks,command=command,finished=finished,
                                        reward=score,category=kind,prediction=pred))
            adv,sd=advantages([s["reward"] for s in sample_rows])
            for entry,val in zip(sample_rows,adv,strict=True):
                entry["advantage"]=val
                batch.append((encoded[first+i],entry["ids"],val))
            groups.append(dict(step=first//BATCH+1,pair_id=row["pair_id"],kind=row["kind"],
                 question=row["text"],expected=row["gold"],reward_std=sd,samples=sample_rows))
        return batch,groups

    def token_logps(net,block):
        ids,att,y,mask=prepare_inputs([(q,a) for q,a,_ in block],tok.pad_token_id)
        def tensor(x):return torch.tensor(x,device="cuda",dtype=torch.long)
        att=tensor(att)
        pos=(att.cumsum(-1)-1).clamp_min(0)
        width=len(y[0])
        out=net(input_ids=tensor(ids),attention_mask=att,position_ids=pos,
                use_cache=False,logits_to_keep=width)
        logits=out.logits[:,-width:,:].float()
        truth=tensor(y)
        loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),truth.flatten(),reduction="none")
        return -loss.view_as(truth),tensor(mask).float()

    def grpo_loss(logp,ref,mask,adv):
        # One on-policy update with group-relative advantages and per-answer means.
        # The current policy generated the samples. Detach the denominator
        # so gradients pass through the numerator. Use the frozen NF4 reference for KL.
        ratio=torch.exp(logp-logp.detach())
        delta=(ref-logp)*mask
        kl=torch.expm1(delta)-delta
        denom=mask.sum(-1).clamp_min(1)
        loss=(((KL*kl-ratio*adv[:,None])*mask).sum(-1)/denom).mean()
        return loss,((kl.detach()*mask).sum(-1)/denom).mean()

    @torch.no_grad()
    def reference_logps(net,params,baseline,blocks):
        current=[p.detach().clone() for p in params]
        try:
            for p,init in zip(params,baseline,strict=True):p.copy_(init)
            return [token_logps(net,b)[0].detach() for b in blocks]
        finally:
            for p,v in zip(params,current,strict=True):p.copy_(v)

    def fit(net,params,steps,probe):
        torch.manual_seed(42)
        net.eval()  # Dropout off. Enable gradients to update the adapter.
        opt=torch.optim.AdamW(params,lr=LR,weight_decay=0.,foreach=False)
        baseline=[p.detach().clone()for p in params]
        logs=[];history=[]
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            samples,groups=rollout(net,step*BATCH)
            logs.extend(groups)
            parts=[samples[i:i+MICRO]for i in range(0,len(samples),MICRO)]
            reference=reference_logps(net,params,baseline,parts)
            sum_loss=0.;sum_kl=0.
            for block,ref in zip(parts,reference,strict=True):
                lp,mask=token_logps(net,block)
                adv=torch.tensor([row[2] for row in block],dtype=torch.float32,device="cuda")
                loss,kl=grpo_loss(lp,ref,mask,adv)
                check(math.isfinite(loss.item()) and math.isfinite(kl.item()),"Non-finite GRPO loss.")
                frac=len(block)/len(samples)
                (loss*frac).backward()
                sum_loss+=loss.item()*frac;sum_kl+=kl.item()*frac
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            rows=[s for g in groups for s in g["samples"]]
            history.append(dict(step=step+1,loss=sum_loss,mean_kl=sum_kl,grad_norm=float(norm.item()),
                 mean_reward=mean([s["reward"]for s in rows]),
                 active_groups=sum(g["reward_std"]>0 for g in groups),
                 by_outcome=dict(Counter(s["category"]for s in rows))))
            if (step+1)%4==0:print("GRPO step",step+1,history[-1],flush=True)
            if step+1 in (16,32):probe("grpo_"+str(step+1))
        return dict(steps=steps,history=history,groups=len(logs),samples=len(logs)*GROUP,
             active_groups=sum(g["reward_std"]>0 for g in logs)),logs

    def experiment(content,steps):
        check(steps in (16,32),"Invalid number of steps.")
        t0=time.monotonic()
        report=dict(experiment="08_grpo",base_model=BASE,model_sha=rev,data_sha=data["DATA_SHA"],
           prompt_source_sha256=PREF_SHA,source_adapter=EXPECTED,
           code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           gpu=torch.cuda.get_device_name(0),instruction=RULE,max_new_tokens=12,
           versions={p:version(p)for p in ("torch","transformers","gradio","peft","bitsandbytes")},
           settings=dict(beta=KL,lr=LR,seed=42,group_size=GROUP,prompts_per_step=BATCH,
              microbatch=MICRO,num_iterations=1,temperature=1.0,top_k=0,top_p=1.0,
              std="population + 1e-4",objective="per-completion mean, on-policy GRPO with frozen SFT KL",
              rewards={"exact":1.0,"false_auto":-1.0,"invalid":-0.5,"other":0.0}),evaluation={})
        raw={}
        with tempfile.TemporaryDirectory() as folder,torch.enable_grad():
            path=Path(folder)
            start=path/"start";start.mkdir()
            for name in EXPECTED:(start/name).write_bytes(content[name])
            net,params,count,init=load_model(start)
            report.update(linear4bit_count=count,loaded_adapter_sha256=init,
                          trainable_parameters=sum(p.numel() for p in params))
            def probe(name):
                score,r,s=evaluate_stage(data,generate(net,prompts),generate(net,swap_prompts))
                report["evaluation"][name]=score
                raw[name]=r;raw[name+"_swap"]=s
                print(name,score["balanced100"]["correct_count"],"/100",flush=True)
            probe("nf4_sft")
            report["training"],raw["rollouts"]=fit(net,params,steps,probe)
            final=path/"grpo"
            net.save_pretrained(str(final),safe_serialization=True,save_embedding_layers=False)
            report["elapsed_s"]=round(time.monotonic()-t0,2)
            return report,bundle(report,raw,final)

    @spaces.GPU(duration=120)
    def full(content):return experiment(content,32)
    @spaces.GPU(duration=90)
    def short(content):return experiment(content,16)
    def submit(path,steps):
        content=read_checkpoint(path)
        report,blob=full(content) if steps==32 else short(content)
        dst=Path(tempfile.mkdtemp(prefix="sayac-"))/f"grpo-{steps}.zip"
        dst.write_bytes(blob)
        return str(dst),views(report),table_rows(report),report
    def go(path):return submit(path,32)
    def quick(path):return submit(path,16)

    with gr.Blocks(title="Sayaç-TR | Experiment 08") as demo:
        gr.Markdown("# Experiment 08 · Choosing commands with GRPO\n"
                    "Select the combined ZIP from experiment 06. The model samples four commands for each question. "
                    "Python executes them and scores each result. All groups are saved.")
        source=gr.File(label="Experiment 06 · hassasiyet-120.zip",file_types=[".zip"],type="filepath")
        with gr.Row():
            btn=gr.Button("GRPO · 32 steps",variant="primary")
            alt=gr.Button("Short run · 16 steps")
        gr.Markdown("The 32-step run includes the step 16 evaluation. Use the short run if time or quota is limited. "
                    "Each click starts a separate GPU call.")
        result=gr.File(label="Adapter and metrics")
        status=gr.Markdown()
        table=gr.Dataframe(headers=["Stage","Correct /100","Both orders /80","False automation /30",
                  "Correct amount /70","Correct review /30","Invalid /100","Pilot /32"],interactive=False)
        details=gr.JSON(label="Rewards, KL and validation")
        for button,fn in ((btn,go),(alt,quick)):
            button.click(fn,inputs=[source],outputs=[result,status,table,details],
                    concurrency_id="gpu",concurrency_limit=1)
    demo.queue(max_size=2).launch()
