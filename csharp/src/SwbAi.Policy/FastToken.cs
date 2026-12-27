using System.Runtime.InteropServices;

namespace SwbAi.Policy;

/// <summary>native/fasttoken（Transformer の価値と方策を CPU で速く計算する C のライブラリ）の呼び出し口。複数のスレッドから同時に呼べる。</summary>
internal sealed unsafe class FastToken : IDisposable
{
    private static readonly Lazy<IntPtr> Lib = new(() =>
    {
        var files = new[] { Environment.GetEnvironmentVariable("SWB_FASTTOKEN"), Path.Combine(AppContext.BaseDirectory, "libfasttoken.so") };
        foreach (var f in files)
            if (f is { Length: > 0 } && File.Exists(f)) return NativeLibrary.Load(f);
        throw new FileNotFoundException("libfasttoken.so が見つかりません（実行ファイルの隣に置くか、SWB_FASTTOKEN で指定）");
    });

    private readonly delegate* unmanaged[Cdecl]<IntPtr, void> _free;

    /// <summary>swb_teacher_set_value_fn にそのまま渡せる関数と、その第 1 引数。</summary>
    public delegate* unmanaged[Cdecl]<IntPtr, byte*, int, float*, int> Function { get; }
    /// <summary>swb_teacher_set_policy_fn に渡せる関数。古い libfasttoken.so なら null。方策の重みのないファイルでは、呼ぶと失敗を返す。</summary>
    public delegate* unmanaged[Cdecl]<IntPtr, byte*, byte*, int, float*, float*, int> PolicyFunction { get; }
    public IntPtr Context { get; private set; }

    private FastToken(string path)
    {
        var lib = Lib.Value;
        var load = (delegate* unmanaged[Cdecl]<byte*, int, IntPtr>)NativeLibrary.GetExport(lib, "ft_load");
        Function = (delegate* unmanaged[Cdecl]<IntPtr, byte*, int, float*, int>)NativeLibrary.GetExport(lib, "ft_value");
        if (NativeLibrary.TryGetExport(lib, "ft_policy", out var policy))
            PolicyFunction = (delegate* unmanaged[Cdecl]<IntPtr, byte*, byte*, int, float*, float*, int>)policy;
        _free = (delegate* unmanaged[Cdecl]<IntPtr, void>)NativeLibrary.GetExport(lib, "ft_free");
        var name = Marshal.StringToCoTaskMemUTF8(path);
        // 分担は探索の側（--search threads=4）で行うので、1 回の採点は 1 スレッドで計算する
        try { Context = load((byte*)name, 1); }
        finally { Marshal.FreeCoTaskMem(name); }
        if (Context == IntPtr.Zero) throw new InvalidOperationException($"{path} を読めないか、この CPU では使えません（AVX512-BF16 が必要）");
    }

    public static FastToken Load(string path) =>
        File.Exists(path) ? new FastToken(path) : throw new FileNotFoundException($"モデルが見つかりません: {path}");

    public void Values(byte* obs, int n, float* output)
    {
        if (Function(Context, obs, n, output) != 0) throw new InvalidOperationException("価値の計算に失敗しました");
    }

    public void Dispose()
    {
        if (Context != IntPtr.Zero) _free(Context);
        Context = IntPtr.Zero;
    }
}
