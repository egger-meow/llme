"""Teacher-forced NLL on original completion and answer-value masks."""
import csv
import os
from pathlib import Path
import sys

home = Path(__file__).resolve().parents[4] / "llm"
sys.path.insert(0, str(home / "bin"))
from llm_finetune import FastLanguageModel, load_and_tokenize_jsonl
import torch
from peft import PeftModel

root = Path(__file__).resolve().parents[3]
path = root / "ref/twin500_sd/finetune/val_8_full_compact.jsonl"
base, tok = FastLanguageModel.from_pretrained(model_name=str(home/"models/base/Qwen3.5-9B"),
    max_seq_length=70000, dtype=torch.bfloat16, load_in_4bit=False, load_in_16bit=True, local_files_only=True)
os.environ.pop("TWIN500_ANSWER_ONLY",None)
full,_ = load_and_tokenize_jsonl(path,tok,70000)
os.environ["TWIN500_ANSWER_ONLY"]="1"
answer,_ = load_and_tokenize_jsonl(path,tok,70000)
aliases = ["qwen3.5-9b-twin500-ft64","qwen3.5-9b-twin500-ft64-answer-only"]
rows = []
for i, name in enumerate(["Base","FT-64","Answer-only"]):
    if i == 1:
        wrapped = PeftModel.from_pretrained(base,home/"models/adapters"/aliases[0])
    if i == 2:
        wrapped.load_adapter(home/"models/adapters"/aliases[1],adapter_name="answer")
        wrapped.set_adapter("answer")
    model = base if i == 0 else wrapped.get_base_model()
    model.eval()
    with torch.inference_mode():
        for j,(f,a) in enumerate(zip(full,answer)):
            assert f["input_ids"] == a["input_ids"]
            ids = torch.tensor([f["input_ids"]],device="cuda")
            h = model.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state[0,:-1]
            fm = torch.tensor(f["labels"][1:],device="cuda") != -100
            am = torch.tensor(a["labels"][1:],device="cuda") != -100
            for label,mask in [("answer",am),("nonanswer",fm & ~am)]:
                positions = mask.nonzero().flatten()
                total = 0.
                for pos in positions.split(128):
                    logits = model.get_output_embeddings()(h[pos]).float()
                    total += torch.nn.functional.cross_entropy(logits,ids[0,pos+1],reduction="sum").item()
                rows.append(dict(model=name,row=j,region=label,tokens=len(positions),nll_sum=total))
            del h
            print(name,j+1,"/8",flush=True)
    with Path(__file__).with_name("validation_nll.csv").open("w") as fh:
        writer = csv.DictWriter(fh,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
