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

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    private static partial IntPtr swb_env_open(string specJson);

    [LibraryImport(Lib)]
    private static partial void swb_env_free(IntPtr env);

    [LibraryImport(Lib)]
    private static unsafe partial IntPtr swb_env_eval(IntPtr env, byte* obs, byte* mask);

    [LibraryImport(Lib)]
    private static partial int swb_env_step(IntPtr env, int action);

    [LibraryImport(Lib)]
    private static partial IntPtr swb_env_view(IntPtr env, long viewer, ulong seed);

    [LibraryImport(Lib)]
    private static partial IntPtr swb_teacher_new(int worlds, int beam, ulong seed);

    [LibraryImport(Lib)]
    private static partial void swb_teacher_free(IntPtr t);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_set_pool(IntPtr t, long classId, long* ids, int n);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_set_prior(IntPtr t, float* bonus, int n);

    [LibraryImport(Lib)]
    private static partial int swb_teacher_act(IntPtr t, IntPtr env);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_last_q(IntPtr t, int* actions, float* values, int cap);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_lethal_stats(IntPtr t, ulong* outp, int n);

    [LibraryImport(Lib, StringMarshalling = StringMarshalling.Utf8)]
    private static partial int swb_teacher_set_param(IntPtr t, string name, float value);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_set_value_fn(IntPtr t, delegate* unmanaged[Cdecl]<IntPtr, byte*, int, float*, int> f, IntPtr ctx, float alpha);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_set_opp_value_fn(IntPtr t, delegate* unmanaged[Cdecl]<IntPtr, byte*, int, float*, int> f, IntPtr ctx);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_set_policy_fn(IntPtr t, delegate* unmanaged[Cdecl]<IntPtr, byte*, byte*, int, float*, float*, int> f, IntPtr ctx);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_last_roll(IntPtr t, int* actions, float* values, int cap);

    [LibraryImport(Lib)]
    private static unsafe partial int swb_teacher_policy_mulligan(IntPtr t, long classA, long classB, long* decks, int me, long* hand, int n);

    [UnmanagedCallersOnly(CallConvs = [typeof(System.Runtime.CompilerServices.CallConvCdecl)])]
    private static unsafe int ValueCallback(IntPtr ctx, byte* obs, int n, float* output)
    {
        try
        {
            var model = (PolicyModel)GCHandle.FromIntPtr(ctx).Target!;
            model.Values(obs, n, output);
            return 0;
        }
        catch
        {
            return -1;
        }
    }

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

    /// <summary>LiveSpec から作った局面。効果の選択まで同じ局面で進めるのに使う。</summary>
    public sealed class Env : IDisposable
    {
        internal IntPtr Handle;

        public Env(string specJson)
        {
            EnsureLoaded();
            lock (Gate)
            {
                Handle = swb_env_open(specJson);
                if (Handle == IntPtr.Zero) throw new SwbNativeException(TakeError());
            }
        }

        /// <summary>合法手の説明（観測は作らない）。</summary>
        public unsafe IReadOnlyList<NativeAction> Actions()
        {
            IntPtr p;
            lock (Gate)
            {
                p = swb_env_eval(Handle, null, null);
                if (p == IntPtr.Zero) throw new SwbNativeException(TakeError());
            }
            return ParseActions(p);
        }

        /// <summary>手番側から見た V4 観測と、合法手の説明。</summary>
        public unsafe (byte[] Obs, IReadOnlyList<NativeAction> Actions) Observe()
        {
            var obs = new byte[ObsSize];
            IntPtr p;
            lock (Gate)
            {
                fixed (byte* o = obs) p = swb_env_eval(Handle, o, null);
                if (p == IntPtr.Zero) throw new SwbNativeException(TakeError());
            }
            return (obs, ParseActions(p));
        }

        /// <summary>viewer（0 か 1）から見える情報だけの局面（LiveSpec と同じ形の JSON）。</summary>
        public JsonElement View(int viewer)
        {
            IntPtr p;
            lock (Gate)
            {
                p = swb_env_view(Handle, viewer, 0);
                if (p == IntPtr.Zero) throw new SwbNativeException(TakeError());
            }
            try
            {
                using var doc = JsonDocument.Parse(Marshal.PtrToStringUTF8(p)!);
                return doc.RootElement.Clone();
            }
            finally { swb_free_string(p); }
        }

        public void Step(int action)
        {
            lock (Gate)
                if (swb_env_step(Handle, action) != 0) throw new SwbNativeException(TakeError());
        }

        public void Dispose()
        {
            if (Handle != IntPtr.Zero) swb_env_free(Handle);
            Handle = IntPtr.Zero;
        }
    }

    /// <summary>swb-core 付属の探索 Bot（教師）。公開情報だけで、相手の伏せ札は設定したカード表から推定する。</summary>
    public sealed class Teacher : IDisposable
    {
        private IntPtr _h;

        public Teacher(int worlds = 2, int beam = 8, ulong seed = 0)
        {
            EnsureLoaded();
            lock (Gate)
            {
                _h = swb_teacher_new(worlds, beam, seed);
                if (_h == IntPtr.Zero) throw new SwbNativeException(TakeError());
            }
        }

        /// <summary>相手の登録デッキ（AiRENA はオープンデッキリスト制）を、伏せ札の推定に使う。</summary>
        public unsafe void SetOpponentDeck(int classId, IReadOnlyList<int> cardIds)
        {
            var ids = cardIds.Select(x => (long)x).ToArray();
            lock (Gate)
                fixed (long* p = ids)
                    if (swb_teacher_set_pool(_h, classId, p, ids.Length) != 0) throw new SwbNativeException(TakeError());
        }

        /// <summary>評価関数の重み（hand_card、hand_power など）や reply_weight を変える。</summary>
        public void SetParam(string name, float value)
        {
            lock (Gate)
                if (swb_teacher_set_param(_h, name, value) != 0) throw new SwbNativeException(TakeError());
        }

        private GCHandle _model;

        /// <summary>探索の葉の評価を、モデルの価値出力（勝ち負け予測）に差し替える。alpha は価値の重み（残りは手書き評価）。</summary>
        public unsafe void SetValueModel(PolicyModel model, float alpha = 1f)
        {
            lock (Gate)
            {
                if (_model.IsAllocated) _model.Free();
                _model = GCHandle.Alloc(model);
                int r = model.Fast is { } fast
                    ? swb_teacher_set_value_fn(_h, fast.Function, fast.Context, alpha)
                    : swb_teacher_set_value_fn(_h, &ValueCallback, GCHandle.ToIntPtr(_model), alpha);
                if (r != 0)
                    throw new SwbNativeException(TakeError());
                // 同じ重みの方策も渡す。使うかどうかは --search の roll_worlds・policy_prior で決まる（どちらもなければ使わない）
                if (model.Fast is { } f && f.PolicyFunction != null && swb_teacher_set_policy_fn(_h, f.PolicyFunction, f.Context) != 0)
                    throw new SwbNativeException(TakeError());
            }
        }

        private GCHandle _oppModel;

        /// <summary>相手視点の局面（相手が次に手を選ぶ葉）だけを別のモデルで採点する。SetValueModel の後に呼ぶ。</summary>
        public unsafe void SetOpponentValueModel(PolicyModel model)
        {
            lock (Gate)
            {
                if (_oppModel.IsAllocated) _oppModel.Free();
                _oppModel = GCHandle.Alloc(model);
                int r = model.Fast is { } fast
                    ? swb_teacher_set_opp_value_fn(_h, fast.Function, fast.Context)
                    : swb_teacher_set_opp_value_fn(_h, &ValueCallback, GCHandle.ToIntPtr(_oppModel));
                if (r != 0)
                    throw new SwbNativeException(TakeError());
            }
        }

        /// <summary>相手視点の局面も SetValueModel のモデルで採点する形に戻す。</summary>
        public unsafe void ClearOpponentValueModel()
        {
            lock (Gate)
            {
                if (swb_teacher_set_opp_value_fn(_h, null, IntPtr.Zero) != 0) throw new SwbNativeException(TakeError());
                if (_oppModel.IsAllocated) _oppModel.Free();
            }
        }

        private PolicyModel? _priorModel;
        private float _priorWeight;

        /// <summary>方策の対数確率がこの値より低い手は、この値とみなす（一度も見ていない手を完全には捨てない）。</summary>
        public const float PriorFloor = -6f;

        /// <summary>手ごとの評価値に weight × 方策の対数確率を足して手を選ぶ。効果の選択（choose）には使わない。null で外す。</summary>
        public unsafe void SetPriorModel(PolicyModel? model, float weight)
        {
            _priorModel = model;
            _priorWeight = weight;
            lock (Gate)
                if (swb_teacher_set_prior(_h, null, 0) != 0) throw new SwbNativeException(TakeError());
        }

        private unsafe void UpdatePrior(Env env)
        {
            if (_priorModel is null) return;
            var (obs, acts) = env.Observe();
            var bonus = PriorBonus(acts, () => _priorModel.Logits(obs), _priorWeight);
            lock (Gate)
                fixed (float* p = bonus)
                    if (swb_teacher_set_prior(_h, p, bonus.Length) != 0) throw new SwbNativeException(TakeError());
        }

        /// <summary>合法手だけで正規化した対数確率 × weight（行動番号順）。効果の選択の途中なら空。</summary>
        public static float[] PriorBonus(IReadOnlyList<NativeAction> acts, Func<float[]> logits, float weight)
        {
            if (acts.Count <= 1 || acts.Any(a => a.Desc.GetProperty("type").GetString() == "choose")) return [];
            var l = logits();
            double max = acts.Max(a => l[a.Action]);
            double logSum = max + Math.Log(acts.Sum(a => Math.Exp(l[a.Action] - max)));
            var bonus = new float[ActionSize];
            foreach (var a in acts) bonus[a.Action] = weight * Math.Max(PriorFloor, (float)(l[a.Action] - logSum));
            return bonus;
        }

        /// <summary>局面 env で選ぶ行動番号（局面は進めない）。</summary>
        public int Act(Env env)
        {
            UpdatePrior(env);
            lock (Gate)
            {
                int a = swb_teacher_act(_h, env.Handle);
                if (a < 0) throw new SwbNativeException(TakeError());
                return a;
            }
        }

        /// <summary>方策が選ぶマリガン。戻す札の、hand の中での番号を返す。decks は先攻・後攻のデッキ。</summary>
        public unsafe List<int> PolicyMulligan(IReadOnlyList<int> first, int firstClass, IReadOnlyList<int> second, int secondClass, bool isFirst, IReadOnlyList<int> hand)
        {
            if (first.Count != 40 || second.Count != 40) throw new SwbNativeException($"デッキが 40 枚ではありません（{first.Count}・{second.Count}）");
            var d = first.Concat(second).Select(x => (long)x).ToArray();
            var h = hand.Select(x => (long)x).ToArray();
            lock (Gate)
                fixed (long* pd = d, ph = h)
                {
                    int bits = swb_teacher_policy_mulligan(_h, firstClass, secondClass, pd, isFirst ? 0 : 1, ph, h.Length);
                    if (bits < 0) throw new SwbNativeException(TakeError());
                    return Enumerable.Range(0, h.Length).Where(i => (bits >> i & 1) == 1).ToList();
                }
        }

        /// <summary>直近の Act の、手ごとの平均評価値（-1〜1）。リーサル計算で決めたときは空。</summary>
        public unsafe IReadOnlyDictionary<int, float> LastValues()
        {
            int* a = stackalloc int[ActionSize];
            float* q = stackalloc float[ActionSize];
            int n;
            lock (Gate) n = swb_teacher_last_q(_h, a, q, ActionSize);
            var d = new Dictionary<int, float>();
            for (int i = 0; i < n; i++) d[a[i]] = q[i];
            return d;
        }

        /// <summary>直近の Act で、続きを方策で打って比べた候補と平均の形勢（--search roll_worlds=...）。比べていなければ空。</summary>
        public unsafe IReadOnlyDictionary<int, float> LastRollouts()
        {
            int* a = stackalloc int[ActionSize];
            float* v = stackalloc float[ActionSize];
            int n;
            lock (Gate) n = swb_teacher_last_roll(_h, a, v, ActionSize);
            var d = new Dictionary<int, float>();
            for (int i = 0; i < n; i++) d[a[i]] = v[i];
            return d;
        }

        /// <summary>リーサル計算の記録（累計）: 計算した回数、見つかった回数、展開した手の数、合計時間・直近の時間（マイクロ秒）、時間切れの回数。</summary>
        public unsafe ulong[] LethalStats()
        {
            var a = new ulong[6];
            lock (Gate)
                fixed (ulong* p = a)
                    if (swb_teacher_lethal_stats(_h, p, a.Length) < 0) throw new SwbNativeException(TakeError());
            return a;
        }

        public void Dispose()
        {
            if (_h != IntPtr.Zero) swb_teacher_free(_h);
            _h = IntPtr.Zero;
            if (_model.IsAllocated) _model.Free();
            if (_oppModel.IsAllocated) _oppModel.Free();
        }
    }

    private static List<NativeAction> ParseActions(IntPtr p)
    {
        string json;
        try { json = Marshal.PtrToStringUTF8(p) ?? "[]"; }
        finally { swb_free_string(p); }
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.EnumerateArray()
            .Select(e => new NativeAction(e.GetProperty("action").GetInt32(), e.GetProperty("desc").Clone()))
            .ToList();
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
