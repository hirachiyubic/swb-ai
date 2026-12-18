using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;
using SwbAi.Core;

namespace SwbAi.Policy;

/// <summary>swb_ffi（native/swb_ffi、swb-core の C ABI ラッパー）の呼び出し口。</summary>
public static partial class SwbNative
{
    public const int ObsSize = 1792;
    public const int ActionSize = 112;
    private const string Lib = "swb_ffi";

    private static readonly object Gate = new();
    private static bool _loaded;

    static SwbNative()
    {
        NativeLibrary.SetDllImportResolver(typeof(SwbNative).Assembly, Resolve);
    }

    /// <summary>
    /// DLL を探す順: 環境変数 SWB_FFI（ファイルのフルパス）→ 実行ファイルの隣（native/ も）→
    /// カレントから親へたどった native/swb_ffi/target/release → OS の既定。
    /// </summary>
    private static IntPtr Resolve(string name, Assembly asm, DllImportSearchPath? path)
    {
        if (name != Lib) return IntPtr.Zero;
        foreach (var f in Candidates())
            if (File.Exists(f) && NativeLibrary.TryLoad(f, out var h)) return h;
        return IntPtr.Zero;
    }

    public static IEnumerable<string> Candidates()
    {
        string file = OperatingSystem.IsWindows() ? "swb_ffi.dll" : OperatingSystem.IsMacOS() ? "libswb_ffi.dylib" : "libswb_ffi.so";
        if (Environment.GetEnvironmentVariable("SWB_FFI") is { Length: > 0 } env) yield return env;
        yield return Path.Combine(AppContext.BaseDirectory, file);
        yield return Path.Combine(AppContext.BaseDirectory, "native", file);
        for (var dir = new DirectoryInfo(Directory.GetCurrentDirectory()); dir != null; dir = dir.Parent)
        {
            yield return Path.Combine(dir.FullName, "native", file);
            yield return Path.Combine(dir.FullName, "native", "swb_ffi", "target", "release", file);
        }
    }

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    private static partial int swb_load_bundle(string path);

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    private static unsafe partial IntPtr swb_live_eval(string specJson, byte* obs, byte* mask);

    [LibraryImport(Lib)]
    private static partial IntPtr swb_last_error();

    [LibraryImport(Lib)]
    private static partial void swb_free_string(IntPtr p);

    [LibraryImport(Lib)]
    private static partial IntPtr swb_version();

    public static string Version => Marshal.PtrToStringUTF8(swb_version()) ?? "";

    /// <summary>swb-core のルールデータ（data/swb_bundle.json）を読む。プロセスで1回だけ実際に読む。</summary>
    public static void EnsureLoaded(string? bundlePath = null)
    {
        lock (Gate)
        {
            if (_loaded) return;
            var path = bundlePath
                ?? Environment.GetEnvironmentVariable("SWB_BUNDLE")
                ?? DataFiles.Find("swb_bundle.json")
                ?? throw new FileNotFoundException("swb-core のルールデータ data/swb_bundle.json が見つかりません");
            if (swb_load_bundle(path) != 0) throw new InvalidOperationException("swb_load_bundle に失敗: " + TakeError());
            _loaded = true;
        }
    }

    /// <summary>swb-core 側の合法手1つ。Desc は describe_action の JSON。</summary>
    public sealed record NativeAction(int Action, JsonElement Desc);

    public sealed record Evaluation(byte[] Obs, bool[] Mask, IReadOnlyList<NativeAction> Actions);

    /// <summary>LiveSpec JSON から局面を作り、V4 観測・合法手マスク・合法手の説明を返す。</summary>
    public static unsafe Evaluation LiveEval(string specJson)
    {
        EnsureLoaded();
        var obs = new byte[ObsSize];
        var mask = new byte[ActionSize];
        IntPtr p;
        lock (Gate)
        {
            fixed (byte* o = obs, m = mask) p = swb_live_eval(specJson, o, m);
            if (p == IntPtr.Zero) throw new SwbNativeException(TakeError());
        }
        string json;
        try { json = Marshal.PtrToStringUTF8(p) ?? "[]"; }
        finally { swb_free_string(p); }
        using var doc = JsonDocument.Parse(json);
        var actions = doc.RootElement.EnumerateArray()
            .Select(e => new NativeAction(e.GetProperty("action").GetInt32(), e.GetProperty("desc").Clone()))
            .ToList();
        return new Evaluation(obs, mask.Select(b => b != 0).ToArray(), actions);
    }

    private static string TakeError()
    {
        var p = swb_last_error();
        if (p == IntPtr.Zero) return "(理由不明)";
        try { return Marshal.PtrToStringUTF8(p) ?? ""; }
        finally { swb_free_string(p); }
    }
}

public sealed class SwbNativeException(string message) : Exception(message);
