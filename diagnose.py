import torch
from armvisionlab import config, executorch_backend as eb
from armvisionlab.workloads import architecture
from torch._subclasses.fake_tensor import FakeTensorMode
C="configs/int8-puzzle/executorch-fp32-guard.yaml"
def look(tag, exp):
    u=architecture.load(exp.workload,0,"denoiser"); w=u.conv_in.weight
    noisy,t,ctx=eb._example(exp,u.config.cross_attention_dim)
    print("DIAG",tag,"conv_in weight",tuple(w.shape),w.stride(),"contiguous",w.is_contiguous(),"channels_last",w.is_contiguous(memory_format=torch.channels_last),flush=True)
    for name,x,wt in (("conv_in",noisy,w),("resnet conv1",torch.randn(1,w.shape[0],*noisy.shape[2:]),u.down_blocks[0].resnets[0].conv1.weight)):
        b=torch._C._select_conv_backend(x,wt,None,[1,1],[1,1],[1,1],False,[0,0],1)
        out=torch.nn.functional.conv2d(x,wt,padding=1)
        with FakeTensorMode() as m: f=torch.nn.functional.conv2d(m.from_tensor(x),m.from_tensor(wt.data),padding=1)
        print("DIAG  ",name,"input",tuple(x.shape),"backend",b,torch._C._conv_determine_backend_memory_format(x,wt,b),"real out",out.stride(),"fake out",f.stride(),flush=True)
    ep=torch.export.export(eb._Denoiser(u).eval(),(noisy,t,ctx))
    ep=ep.run_decompositions({})
    odd=[(n.name,str(n.target)) for n in ep.graph.nodes if isinstance(n.meta.get("val"),torch.Tensor) and n.meta["val"].dim()==4 and not n.meta["val"].is_contiguous()]
    print("DIAG   exported nodes with a non-contiguous 4-D value:",len(odd),odd[:6],flush=True)
print("DIAG torch",torch.__version__,"threads",torch.get_num_threads(),"mkldnn",torch.backends.mkldnn.is_available())
look("random-mini", config.load("configs/smoke-executorch-int8.yaml"))
e=config.override(config.load(C),["workload.height=256","workload.width=256"])
look("random-tiny-sd", config.override(e,["workload.source=random-tiny-sd"]))
look("pretrained", e)
