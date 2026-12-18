using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;

namespace SwbAi.Policy;

/// <summary>段階2の BC 方策（train_bc.py が出す bc_policy.onnx。入力 obs[n,1792]、出力 logits[n,112]）。</summary>
public sealed class PolicyModel : IDisposable
{
    private readonly InferenceSession _session;

    public PolicyModel(string onnxPath)
    {
        if (!File.Exists(onnxPath)) throw new FileNotFoundException($"ONNX モデルが見つかりません: {onnxPath}");
        var opt = new SessionOptions { IntraOpNumThreads = 1, InterOpNumThreads = 1 };
        _session = new InferenceSession(onnxPath, opt);
        Path_ = onnxPath;
    }

    public string Path_ { get; }

    /// <summary>V4 観測（バイト列）から 112 個のロジットを返す。</summary>
    public float[] Logits(byte[] obs)
    {
        var x = new DenseTensor<float>([1, SwbNative.ObsSize]);
        for (int i = 0; i < obs.Length; i++) x[0, i] = obs[i];
        using var r = _session.Run([NamedOnnxValue.CreateFromTensor("obs", x)], ["logits"]);
        return r.First().AsEnumerable<float>().ToArray();
    }

    public void Dispose() => _session.Dispose();
}
