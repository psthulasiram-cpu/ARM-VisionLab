import traceback, torch
from pathlib import Path
from armvisionlab import config, executorch_backend as eb
from armvisionlab.workloads import architecture
def attempt(tag, f):
    try: print("DIAG", tag, f(), flush=True)
    except Exception as e: print("DIAG", tag, "FAILED", repr(e)[:400].replace("\n"," "), "|", traceback.format_exc().strip().splitlines()[-4][:200], flush=True)
def odd(ep): return [(n.name,str(n.target),tuple(n.meta["val"].shape),n.meta["val"].stride()) for n in ep.graph.nodes if isinstance(n.meta.get("val"),torch.Tensor) and n.meta["val"].dim()==4 and not n.meta["val"].is_contiguous()]
def look(tag, exp):
    u=architecture.load(exp.workload,0,"denoiser"); x=eb._example(exp,u.config.cross_attention_dim)
    four=[(n,tuple(p.shape),p.stride()) for n,p in u.named_parameters() if p.dim()==4 and not p.is_contiguous()]
    print("DIAG",tag,"non-contiguous conv weights:",len(four),four[:3],"requires_grad",u.conv_in.weight.requires_grad,type(u.conv_in.weight).__name__,flush=True)
    w=u.conv_in.weight
    attempt(tag+" backend", lambda: (lambda b:(str(b),str(torch._C._conv_determine_backend_memory_format(x[0],w,b))))(torch._C._select_conv_backend(x[0],w,None,[1,1],[1,1],[1,1],False,[0,0],1)))
    attempt(tag+" real conv_in stride", lambda: u.conv_in(x[0]).stride())
    ep=torch.export.export(eb._Denoiser(u).eval(),x)
    attempt(tag+" exported, odd nodes", lambda: (len(odd(ep)),odd(ep)[:4]))
    ep2=ep.run_decompositions({})
    attempt(tag+" decomposed, odd nodes", lambda: (len(odd(ep2)),odd(ep2)[:4]))
    def go():
        eb.compile_denoiser(exp); eb.Program(eb.program_path(exp),exp.runtime.threads)(*x); return "ran"
    attempt(tag+" compile and run", go)
print("DIAG torch",torch.__version__,"threads",torch.get_num_threads(),"cpus",__import__("os").cpu_count())
base=config.load("configs/int8-puzzle/executorch-fp32-guard.yaml")
for threads in (2,4):
    torch.set_num_threads(threads)
    look(f"mini 64 t{threads}", config.override(config.load("configs/smoke-executorch-int8.yaml"),["runtime.dtype=float32",f"runtime.threads={threads}"]))
    look(f"random tiny-sd 256 t{threads}", __import__("dataclasses").replace(config.override(base,["workload.source=random-tiny-sd","workload.height=256","workload.width=256"]),seed=threads))
look("pretrained 256", config.override(base,["workload.height=256","workload.width=256"]))
