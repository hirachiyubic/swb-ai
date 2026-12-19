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

    /// <summary>n 局面ぶんの V4 観測（n×1792 バイト）から、手番側から見た価値（-1〜1）を返す。</summary>
    public unsafe void Values(byte* obs, int n, float* output)
    {
        int size = SwbNative.ObsSize;
        var x = new DenseTensor<float>([n, size]);
        var span = x.Buffer.Span;
        for (int i = 0; i < n * size; i++) span[i] = obs[i];
        using var r = _session.Run([NamedOnnxValue.CreateFromTensor("obs", x)], ["value"]);
        int k = 0;
        foreach (float v in r.First().AsEnumerable<float>())
        {
            if (k >= n) break;
            output[k++] = v;
        }
    }

    public void Dispose() => _session.Dispose();
}
