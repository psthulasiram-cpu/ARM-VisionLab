import torch, glob, os
from armvisionlab import config, executorch_backend as eb
from armvisionlab.workloads import architecture
from diffusers import UNet2DConditionModel, AutoencoderKL
from huggingface_hub import list_repo_files
from pathlib import Path
base=config.load("configs/int8-puzzle/executorch-fp32-guard.yaml"); w=base.workload
print("DIAG files", [f for f in list_repo_files(w.model_id, revision=w.revision) if "unet" in f or "vae" in f or "scheduler" in f])
raw=UNet2DConditionModel.from_pretrained(w.model_id, subfolder="unet", revision=w.revision)
print("DIAG loaded from", [os.path.basename(p) for p in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--segmind--tiny-sd/snapshots/*/unet/*"))], "dtype", raw.dtype)
def odd(m): return [(n,tuple(p.shape),p.stride()) for n,p in m.named_parameters() if p.dim()==4 and p.stride()!=torch.empty(p.shape).stride()]
print("DIAG raw UNet: 4-D weights", sum(p.dim()==4 for p in raw.parameters()), "with unusual strides", len(odd(raw)), odd(raw)[:3])
print("DIAG all 1x1:", all(s[2:]==(1,1) for _,s,_ in odd(raw)), "1x1 weights in total", sum(p.dim()==4 and p.shape[2:]==(1,1) for p in raw.parameters()))
vae=AutoencoderKL.from_pretrained(w.model_id, subfolder="vae", revision=w.revision); print("DIAG raw VAE unusual:", len(odd(vae)), odd(vae)[:2])
import json; from huggingface_hub import hf_hub_download
print("DIAG scheduler", json.dumps(json.load(open(hf_hub_download(w.model_id,"scheduler/scheduler_config.json",revision=w.revision)))))
for dt in ("float32","int8"):
    e=config.override(base,["workload.height=256","workload.width=256",f"runtime.dtype={dt}"])
    u=architecture.load(e.workload,0,"denoiser"); x=eb._example(e,768)
    with torch.no_grad(): ref=u(x[0],x[1],encoder_hidden_states=x[2]).sample
    eb.compile_denoiser(e); out=eb.Program(eb.program_path(e),2)(*x)
    print("DIAG fixed", dt, "unusual", len(odd(u)), "ran; signal-to-noise against PyTorch", round(float(10*torch.log10(ref.pow(2).mean()/(ref-out).pow(2).mean())),1),"dB",flush=True)
