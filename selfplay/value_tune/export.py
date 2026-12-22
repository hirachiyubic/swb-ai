from ft import *
def save(n,base,out):
    m=onnx.load(base); d={'body.0.weight':n.a.weight,'body.0.bias':n.a.bias,'body.2.weight':n.b.weight,'body.2.bias':n.b.bias,'value.weight':n.v.weight,'value.bias':n.v.bias}
    for i in m.graph.initializer:
        if i.name in d: i.CopyFrom(H.from_array(d[i.name].detach().numpy().astype(np.float32),i.name))
    onnx.checker.check_model(m); onnx.save(m,out)
if __name__=='__main__':
    # export.py 元 出力 lr エポック
    base,out,lr,ep=sys.argv[1:5]; X,M,g,cl,info=load(); y=M[:,1]; w=1/np.bincount(g)[g]; w=w/w.mean()
    n=fit(X,y,w,'all',float(lr),int(ep),0,base=base); save(n,base,out)
    import onnxruntime as ort
    v=ort.InferenceSession(out).run(['value'],{'obs':X[:500].astype(np.float32)})[0]; print(out,'games',g.max()+1,'一致誤差',abs(v-np.tanh(pred(n,X[:500]))).max())
