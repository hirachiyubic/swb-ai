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
        // 入力用の配列は使い回す。呼ぶたびに n×1792 個の float を新しく確保すると、大きな配列が回収されるまでメモリが膨らむ
        int size = SwbNative.ObsSize;
        for (int start = 0; start < n; start += ValueBatch)
        {
            int m = Math.Min(ValueBatch, n - start);
            _valueInput ??= new float[ValueBatch * size];
            var span = _valueInput.AsSpan(0, m * size);
            byte* src = obs + (long)start * size;
            for (int i = 0; i < span.Length; i++) span[i] = src[i];
            var x = new DenseTensor<float>(_valueInput.AsMemory(0, m * size), [m, size]);
            using var r = _session.Run([NamedOnnxValue.CreateFromTensor("obs", x)], ["value"]);
            int k = 0;
            foreach (float v in r.First().AsEnumerable<float>())
            {
                if (k >= m) break;
                output[start + k++] = v;
            }
        }
    }

    /// <summary>価値の計算を1回に流す局面数の上限（ONNX Runtime が確保するメモリはこの大きさで頭打ちになる）。</summary>
    public const int ValueBatch = 4096;
    private float[]? _valueInput;

    public void Dispose() => _session.Dispose();
}
