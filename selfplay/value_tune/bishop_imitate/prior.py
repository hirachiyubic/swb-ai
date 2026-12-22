# 方策の対数確率 × 重みを探索の評価に足す（C# の --prior-model と同じ）
import numpy as np,ctypes as C,onnxruntime as ort,json
S={}
def sess(m):
    if m not in S:
        so=ort.SessionOptions(); so.intra_op_num_threads=1; so.inter_op_num_threads=1; S[m]=ort.InferenceSession('/home/user/models/'+m+'.onnx',so,providers=['CPUExecutionProvider'])
    return S[m]
def setup(L):
    L.swb_env_eval.restype=C.c_void_p; L.swb_env_eval.argtypes=[C.c_void_p]*3; L.swb_teacher_set_prior.argtypes=[C.c_void_p,C.c_void_p,C.c_int]
def apply(L,t,e,m,w):
    x=np.zeros(1792,np.uint8);mk=np.zeros(112,np.uint8);q=L.swb_env_eval(e,x.ctypes.data,mk.ctypes.data);s=C.string_at(q);L.swb_free_string(q)
    if b'"choose"' in s: L.swb_teacher_set_prior(t,None,0); return
    l=sum(np.where(mk>0,sess(k).run(['logits'],{'obs':x[None].astype(np.float32)})[0][0],-1e9) for k in m.split('+'))/len(m.split('+')); l=l-l.max(); l=l-np.log(np.exp(l).sum())
    b=(w*np.maximum(l,-6.)).astype(np.float32); b[mk==0]=0; assert L.swb_teacher_set_prior(t,b.ctypes.data,112)==0
