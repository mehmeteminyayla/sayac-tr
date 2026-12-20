"Sayaç-TR | 09 | Locked evaluation of frozen models"
import io
import hashlib
import json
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


def record(rows,preds):
    return [dict(uid=r["uid"],kind=r["kind"],question=r["text"],expected=r["gold"],
                 prediction=s,correct=parse(s)==r["gold"]) for r,s in zip(rows,preds,strict=True)]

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

def check(condition,message):
    if not condition: raise ValueError(message)

INPUT_SHA="d2f013b68f66af1ed11c533e9d56e60bde2a1c3352db4b2d01d02ea3a629e04a"
REV="7ae557604adf67be50417f59c2c2f167def9a775"

MODELS={"nf4":"NF4 QLoRA · primary","bf16":"BF16 LoRA · comparator",
        "chosen":"Extra SFT · 32","dpo":"DPO · 32","grpo":"GRPO · 32","base":"Base · BF16"}
SPLITS={"both":("test","stress"),"test":("test",),"stress":("stress",)}
def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def read_inputs(path,variant,scope):
    check(variant in MODELS and scope in SPLITS,"Invalid model or split.")
    check(path and Path(path).is_file(),"Select kilitli-girdiler.zip.")
    check(Path(path).stat().st_size<=16*1024*1024,"Select the inner ZIP only.")
    blob=Path(path).read_bytes()
    check(sha(blob)==INPUT_SHA,"Verification failed. Extract the outer archive and select the original kilitli-girdiler.zip.")
    with zipfile.ZipFile(io.BytesIO(blob)) as src:
        protocol=json.loads(src.read("protocol.json"))
        check(protocol["rule_sha256"]==sha(RULE.encode()) and protocol["model_sha"]==REV
              and protocol["base_model"]==BASE,"Model or prompt changed.")
        settings=protocol["models"][variant]
        adapter={}
        for name,expected in settings["files"].items():
            buf=src.read(variant+"/"+name)
            check(sha(buf)==expected,"Adapter file changed.")
            adapter[name]=buf
        data={}
        for split in SPLITS[scope]:
            raw=src.read(split+".jsonl")
            expected=protocol["split"][split]
            check(sha(raw)==expected["sha256"],"Data digest changed.")
            records=[json.loads(line) for line in raw.splitlines()]
            check(len(records)==len({r["uid"] for r in records})==expected["n"],"Unexpected IDs or record count.")
            check(all(r["uid"].startswith(split+"-") and r["text"] and parse(r["gold"]) for r in records),
                  "Invalid split or label format.")
            data[split]=records
    return protocol,adapter,data

def score(data,commands):
    check(sum(map(len,data.values()))==len(commands),"Missing predictions. Partial results were discarded.")
    metrics,records={},{}
    offset=0
    for name,rows in data.items():
        evaluated,values=evaluate_routes(rows,commands[offset:offset+len(rows)])
        offset+=len(rows)
        values["false_auto_count"]=sum(x["expected"].startswith("KONTROL=")
              and x["prediction"].startswith("WH=") for x in evaluated)
        values["numeric_coverage"]=values["n_mae"]/values["numeric_n"] if values["numeric_n"] else None
        metrics[name]=values
        records[name]=evaluated
    return metrics,records

def package(variant,scope,protocol,meta,data,commands):
    metrics,rows=score(data,commands)
    stats_by_split=[]
    for split,m in metrics.items():
        mae=f'{m["mae_wh"]/1000:.3f}' if m["n_mae"] else "—"
        stats_by_split.append([split,f'{m["correct_count"]}/{m["n"]}',f'{100*m["em"]:.2f}%',
              f'{m["false_auto_count"]}/{m["review_n"]}',m["invalid_count"],
              f'{m["n_mae"]}/{m["numeric_n"]}',mae])
    report=dict(experiment="09_locked",variant=variant,scope=scope,protocol=protocol,
                code_sha256=sha(Path(__file__).read_bytes()),input_sha256=INPUT_SHA,
                execution=meta,evaluation=metrics,instruction=RULE)
    suffix="" if scope=="both" else "-"+scope
    output=Path(tempfile.mkdtemp())/f"kilitli-{variant}{suffix}.zip"
    with zipfile.ZipFile(output,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("metrics.json",json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
        for split,records in rows.items():
            z.writestr(split+".jsonl","".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    return str(output),f"**{MODELS[variant]}** · {len(commands)} records completed. Download the results ZIP.",stats_by_split

if __name__ == "__main__":
    import spaces
    import gradio as gr
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev=REV
    tok=AutoTokenizer.from_pretrained(BASE,revision=rev,trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token=tok.eos_token
    tok.padding_side="left"
    def text(r):
        return tok.apply_chat_template([dict(role="user",content=RULE+"\n"+r["text"])],
            add_generation_prompt=True,tokenize=False)
    # Cache the weights. Only the active model goes to the GPU.
    snapshot_download(repo_id=BASE,revision=rev,
         allow_patterns=["*.safetensors","*.json","*.txt","*.jinja","*.model"])
    @torch.inference_mode()
    def generate(model, items):
        count=len(items)
        model.eval()
        texts=[]
        for i in range(0,count,32):
            x=tok(items[i:min(i+32,count)],padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
            y=model.generate(**x,do_sample=False,max_new_tokens=12,pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id,use_cache=True)
            texts+=tok.batch_decode(y[:,x.input_ids.shape[1]:],skip_special_tokens=True)
        return texts

    def load_model(local,mode):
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

        check(len(layers)==(168 if mode=="nf4" else 0),"Unexpected quantization.")
        net=core if local is None else PeftModel.from_pretrained(
            core,str(local),is_trainable=False,local_files_only=True)
        expected=0 if local is None else 540672
        check(sum(p.numel() for n,p in net.named_parameters() if "lora_" in n)==expected,
              "Unexpected adapter size.")
        net.requires_grad_(False)
        net.eval()
        return net,len(layers)

    @spaces.GPU(duration=120)
    def infer(mode,adapter,prompts):
        start=time.monotonic()
        torch.manual_seed(42)
        with tempfile.TemporaryDirectory() as folder:
            for name,buf in adapter.items():
                (Path(folder)/name).write_bytes(buf)
            net,layers=load_model(folder if adapter else None,mode)
            commands=generate(net,prompts)
            runtime=dict(precision=mode,linear4bit_count=layers,seconds=time.monotonic()-start,
                         gpu=torch.cuda.get_device_name(0),trainable_parameters=0,
                         versions={p:version(p) for p in ("torch","transformers","gradio","peft","bitsandbytes")})
        return commands,runtime

    def submit(path,variant,scope):
        try:
            protocol,adapter,data=read_inputs(path,variant,scope)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        # Only the prompt goes to the model. Labels stay on the CPU.
        prompts=[text(r) for rows in data.values() for r in rows]
        mode=protocol["models"][variant]["precision"]
        commands,meta=infer(mode,adapter,prompts)
        return package(variant,scope,protocol,meta,data,commands)

    with gr.Blocks(title="Sayaç-TR | Experiment 09") as demo:
        gr.Markdown("# Experiment 09 · Locked evaluation\n"
                    "For the first run, keep NF4 and both splits selected. "
                    "Each click runs inference for one model and uses GPU quota. All weights remain frozen.")
        source=gr.File(label="kilitli-girdiler.zip",file_types=[".zip"],type="filepath")
        variant=gr.Dropdown(choices=[(label,key) for key,label in MODELS.items()],value="nf4",label="Model")
        scope=gr.Dropdown(choices=[("Test + stress · 2,800","both"),("Test only · 2,000","test"),
                           ("Stress only · 800","stress")],value="both",label="Split")
        run=gr.Button("Run locked evaluation",variant="primary")
        result=gr.File(label="Results archive",interactive=False)
        status=gr.Markdown()
        table=gr.Dataframe(headers=["Split","Correct","Exact match","False automation / review cases",
                   "Invalid","Numeric coverage","MAE (kWh)"],interactive=False)
        gr.Markdown("MAE covers only cases with a numeric target and a numeric prediction. "
                    "False automation means returning consumption when review was required. "
                    "Test and stress results appear separately. Keep the model and rules fixed throughout evaluation.")
        run.click(submit,inputs=[source,variant,scope],outputs=[result,status,table],
                  concurrency_id="gpu",concurrency_limit=1)
    demo.queue(max_size=2).launch()
