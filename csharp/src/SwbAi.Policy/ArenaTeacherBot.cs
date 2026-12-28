using System.Text.Json;
using SwbAi.Arena;
using SwbAi.Core;

namespace SwbAi.Policy;

/// <summary>
/// swb-core 付属の探索 Bot（教師）で手番の行動と効果の選択を決める Bot。
/// AiRENA の state を LiveSpec に組み立てて swb-core の局面に戻し、そこで探索する。
/// 相手の伏せ札は相手の登録デッキ（initialDeck、オープンデッキリスト制で公開）から推定する。
/// マリガンと、局面を作れなかったときは RuleBot に任せる。
/// </summary>
public sealed class ArenaTeacherBot : IArenaBot, IDisposable
{
    private readonly CardDb _cards;
    private readonly SwbNative.Teacher _teacher;
    private readonly RuleBot _fallback;
    private readonly IReadOnlyDictionary<int, int>? _mulliganKeep;
    private readonly int _secondPlan;
    /// <summary>--search policy_only=1。手・効果の選択・マリガンを、すべて方策の一番高い手で決める。</summary>
    private readonly bool _policyOnly;
    /// <summary>--search policy_mulligan=1。先読みは残し、マリガンだけ方策で決める（policy_only=1 なら常に方策）。</summary>
    private readonly bool _policyMulligan;
    private PolicyModel? _oppValueModel;
    private int? _oppValueClass;
    private bool _oppValueOn;
    private readonly Action<string> _log;

    /// <summary>探索 Bot 同士の対戦で選んだ評価関数の重み（--weights を指定しないときに使う）。</summary>
    public static readonly IReadOnlyDictionary<string, float> TunedWeights = new Dictionary<string, float>
    {
    };

    public ArenaTeacherBot(CardDb cards, int worlds = 2, int beam = 8, ulong seed = 0, Action<string>? log = null,
        IReadOnlyDictionary<string, float>? weights = null, PolicyModel? valueModel = null, float valueAlpha = 1f, int? worldChunk = null,
        IReadOnlyDictionary<string, float>? search = null, PolicyModel? oppValueModel = null, int? oppValueClass = null,
        IReadOnlyDictionary<int, int>? mulliganKeep = null, PolicyModel? priorModel = null, float priorWeight = 0.03f)
    {
        _cards = cards;
        _teacher = new SwbNative.Teacher(worlds, beam, seed);
        foreach (var (k, v) in weights ?? TunedWeights) _teacher.SetParam(k, v);
        // 元の探索（compact=0）で世界を何個ずつ探索するか（既定 4）。0 で分けない。既定の「局面を小さく持つ探索」では使わない
        if (worldChunk is { } wc) _teacher.SetParam("world_chunk", wc);
        // 探索の作りの設定（compact、node_cap、reply_beam など。swb_teacher_set_param の名前）
        foreach (var (k, v) in search ?? new Dictionary<string, float>())
            if (k != "policy_mulligan") _teacher.SetParam(k, v); // policy_mulligan はこちら側だけの設定
        if (valueModel is not null) _teacher.SetValueModel(valueModel, valueAlpha);
        // oppValueClass があれば、相手がそのクラスの対局でだけ相手用モデルを使う（対局の初めに切り替える）
        if (valueModel is not null && oppValueModel is not null)
        {
            _oppValueModel = oppValueModel;
            _oppValueClass = oppValueClass;
            if (oppValueClass is null) _teacher.SetOpponentValueModel(oppValueModel);
        }
        // 上位の手をまねた方策の対数確率を、探索の評価値に足す
        if (priorModel is not null) _teacher.SetPriorModel(priorModel, priorWeight);
        _mulliganKeep = mulliganKeep;
        // 後攻の方針（エクストラPPは探索側、マリガンはこちら）
        _secondPlan = (int)(search?.GetValueOrDefault("second_plan") ?? 0f);
        _policyOnly = (search?.GetValueOrDefault("policy_only") ?? 0f) != 0f;
        _policyMulligan = _policyOnly || (search?.GetValueOrDefault("policy_mulligan") ?? 0f) != 0f;
        _fallback = new RuleBot(cards) { MulliganKeep = mulliganKeep };
        _log = log ?? (_ => { });
        Name = _policyOnly ? "policy_only" : $"teacher:{worlds}:{beam}" + (valueModel is null ? "" : $":value{valueAlpha}") + (priorModel is null ? "" : $":prior{priorWeight}");
    }

    public string Name { get; }
    public int SearchMoves { get; private set; }
    public int FallbackMoves { get; private set; }
    /// <summary>リーサル計算（--search lethal_nodes=...）で手順が見つかり、その手を打った回数。</summary>
    public int LethalMoves { get; private set; }
    /// <summary>リーサル計算で手順が見つかった手番の数（同じ手番の続きの手は数えない）。</summary>
    public int LethalTurns { get; private set; }
    /// <summary>リーサル計算1回の最大時間（秒）。</summary>
    public double LethalMaxSeconds { get; private set; }
    private string _lastLethalTurn = "";
    private ulong _lethalFound;
    private string _unknownGame = "";
    // 直前の探索で、手番を終える手の評価が負け確定に近かったか
    private bool _hopeless;
    private const float Hopeless = -0.95f;
    /// <summary>札を出す手が、何も出さずに終える手よりこれだけ低くても出す。実戦で見つかった無駄なパスの差は 0.005 と 0 だった。</summary>
    private const float PassMargin = 0.02f;
    /// <summary>PP を4以上余らせるときの幅。8PP 残して5コストの札を出さずに終えた対局があり、選び直すたびに差が 0.02 をまたいでいた。</summary>
    private const float BigPassMargin = 0.06f;
    /// <summary>PP を6以上余らせるときの幅。相手の体力が残り1の場面で10PP 残して終えた対局では、評価の差が 0.47 もあった（手札0枚を低く見すぎる）。</summary>
    private const float HugePassMargin = 0.5f;
    private static float MarginFor(int pp) => pp >= 6 ? HugePassMargin : pp >= 4 ? BigPassMargin : PassMargin;
    // 直前の自分の手と、その後の局面の予測（Forecast で実際と比べて記録する）
    private (string Turn, string Move, string Expected)? _forecast;
    public IReadOnlyList<int>? PlannedChoices { get; private set; }

    public int Choose(GameView view, IReadOnlyList<Candidate> candidates) => _fallback.Choose(view, candidates);

    public int ChooseArena(GameStateResponse state, GameView view, IReadOnlyList<ArenaCandidate> pool)
    {
        PlannedChoices = null;
        var unknown = UnknownCards.Replace(state, _cards);
        if (unknown.Count > 0 && _unknownGame != state.GameId)
        {
            _unknownGame = state.GameId;
            _log($"  知らないカード {unknown.Count} 種を代わりのカードで読みます: {string.Join(",", unknown)}");
        }
        if (view.Phase == Phase.Main && pool.All(c => c.Candidate.Kind != ActKind.Mulligan))
        {
            foreach (var opt in new[] { new LiveSpecBuilder.Options(), new LiveSpecBuilder.Options(PublicHand: false), new LiveSpecBuilder.Options(Crests: false, PublicHand: false), new LiveSpecBuilder.Options(false, false, false, false, false) })
            {
                try
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    int i = Search(state, pool, opt);
                    if (sw.Elapsed.TotalSeconds > 10) _log($"  探索に {sw.Elapsed.TotalSeconds:F0}秒かかりました");
                    if (i >= 0)
                    {
                        SearchMoves++;
                        if (!_policyOnly && pool[i].Candidate.Kind == ActKind.EndTurn && GivesUp(view, pool, _hopeless))
                        {
                            // どの手順でも次に負けると読むと、探索はどれも同じ点と見て何も出さずに終える。相手が見落とすかもしれないので、出せる札は出す
                            int k = _fallback.Choose(view, pool.Select(p => p.Candidate).ToList());
                            if (pool[k].Candidate.Kind != ActKind.EndTurn)
                            {
                                _log("  次の相手の攻撃で倒される場面。札を残したまま終えず、出せるだけ出します");
                                _forecast = null;
                                PlannedChoices = null;
                                return k;
                            }
                        }
                        return i;
                    }
                    _log("  探索の手が AiRENA の合法手と対応しませんでした。RuleBot で選びます");
                    break;
                }
                catch (SwbNativeException e)
                {
                    _log($"  探索に失敗（{(opt.History ? "履歴あり" : "履歴なし")}・{(opt.Crests ? "紋章あり" : "紋章なし")}）: {e.Message}");
                }
            }
        }
        if (_policyMulligan && pool.Any(c => c.Candidate.Kind == ActKind.Mulligan) && PolicyMulligan(state, view, pool) is { } m)
        {
            SearchMoves++;
            return m;
        }
        if (_mulliganKeep is not null)
        {
            // 相手のデッキは対局の初めから公開されているので、相手クラス別の表があればそちらを使う
            var opp = state.YourSeat == 0 ? state.Battle.Second : state.Battle.First;
            int cls = Decks.ClassOf(opp.InitialDeck.Select(c => c.CardId));
            _fallback.MulliganKeep = Decks.ResolveMulligan(_mulliganKeep, cls, view.IsFirst);
            bool second = _secondPlan > 0 && !view.IsFirst && ReferenceEquals(_mulliganKeep, Decks.NightmareMulligan);
            if (second) _fallback.MulliganKeep = Decks.NightmareSecondMulligan(_secondPlan, cls, view.Hand.Select(h => h.CardId));
            if (pool.Any(c => c.Candidate.Kind == ActKind.Mulligan)) _log($"  マリガン: 相手クラス {cls}・{(view.IsFirst ? "先攻" : "後攻")}" + (second ? $"（後攻の方針 {_secondPlan}）" : ""));
        }
        FallbackMoves++;
        PlannedChoices = null;
        return _fallback.Choose(view, pool.Select(p => p.Candidate).ToList());
    }

    /// <summary>
    /// 負けが見えているのに、出せる札を残して手番を終えようとしているか。負けと見るのは、探索がどの手順でも負けと読んだとき（hopeless）か、
    /// 守護がなく相手の場の攻撃力だけで倒されるとき。
    /// </summary>
    public static bool GivesUp(GameView view, IReadOnlyList<ArenaCandidate> pool, bool hopeless = false) =>
        (hopeless || (!view.Me.HasGuard && view.Opp.Board.Where(u => !u.IsAmulet).Sum(u => u.Attack) >= view.Me.Life))
        && pool.Any(p => p.Candidate.Kind is ActKind.Play or ActKind.PlayEnhanced or ActKind.PlayAccelerate or ActKind.PlayCrystallize);

    private int Search(GameStateResponse state, IReadOnlyList<ArenaCandidate> pool, LiveSpecBuilder.Options opt)
    {
        var node = LiveSpecBuilder.BuildNode(state, _cards, opt);
        string spec = node.ToJsonString();
        var opp = state.YourSeat == 0 ? state.Battle.Second : state.Battle.First;
        if (_oppValueModel is not null && _oppValueClass is { } only)
        {
            bool use = (int)node["opp"]!["class_id"]! == only;
            if (use != _oppValueOn)
            {
                if (use) _teacher.SetOpponentValueModel(_oppValueModel); else _teacher.ClearOpponentValueModel();
                _oppValueOn = use;
                _log(use ? "  相手用モデルを使います" : "  相手用モデルを外します");
            }
        }
        if (opp.InitialDeck.Count > 0)
            _teacher.SetOpponentDeck((int)node["opp"]!["class_id"]!, opp.InitialDeck.Select(c => c.CardId).ToList());

        using var env = new SwbNative.Env(spec);
        using var specDoc = JsonDocument.Parse(spec);
        int a = _teacher.Act(env);
        var ls = _teacher.LethalStats();
        if (ls[0] > 0) LethalMaxSeconds = Math.Max(LethalMaxSeconds, ls[4] / 1e6);
        if (ls[1] > _lethalFound)
        {
            _lethalFound = ls[1];
            LethalMoves++;
            string turn = $"{state.GameId}:{state.Battle.TotalTurns}";
            if (turn != _lastLethalTurn) { LethalTurns++; _lastLethalTurn = turn; _log($"  リーサル計算: このターンで倒し切る手順あり（{ls[4] / 1000.0:F0}ms）"); }
        }
        if (_forecast is { } f)
        {
            _forecast = null;
            if (f.Turn == $"{state.GameId}:{state.Battle.TotalTurns}" && opt == new LiveSpecBuilder.Options())
            {
                string actual = Forecast.Summary(node);
                if (actual != f.Expected) _log($"  予測と違う: {f.Move}\n    予測 {f.Expected}\n    実際 {actual}");
            }
        }
        var acts = env.Actions();
        var chosen = acts.FirstOrDefault(x => x.Action == a) ?? throw new SwbNativeException($"探索の手 {a} が合法手にありません");
        _hopeless = false;
        if (chosen.Desc.GetProperty("type").GetString() == "end_turn")
        {
            // 続きを方策で打って比べたときは、その結果で見る。探索の評価値に合わせた広い幅は使わない（方策が選んだ終わり方を上書きしないため）
            var rolled = _teacher.LastRollouts();
            var q = rolled.Count > 0 ? rolled : _teacher.LastValues();
            float margin = rolled.Count > 0 ? PassMargin : MarginFor((state.YourSeat == 0 ? state.Battle.First : state.Battle.Second).Pp);
            if (q.TryGetValue(a, out float end))
            {
                _hopeless = end <= Hopeless;
                // 札を出してもほぼ同じ評価なら、PP を余らせて終えずに出す（評価の誤差で何も出さないターンができるのを防ぐ）
                var play = acts.Where(x => x.Desc.GetProperty("type").GetString() is "play" or "play_special" && q.ContainsKey(x.Action)).MaxBy(x => q[x.Action]);
                if (!_hopeless && play is not null && q[play.Action] >= end - margin)
                {
                    _log($"  PP を残して終える手（{end:F3}）とほぼ同じ評価なので、札を出します（{q[play.Action]:F3}）");
                    chosen = play;
                    a = play.Action;
                }
            }
        }
        // エクストラPP は AiRENA では自動で使われるので送らない。swb-core 側で使ってから次の手を選び直す
        for (int k = 0; k < 2 && chosen.Desc.GetProperty("type").GetString() == "use_extra_pp"; k++)
        {
            env.Step(a);
            a = _teacher.Act(env);
            acts = env.Actions();
            chosen = acts.FirstOrDefault(x => x.Action == a) ?? throw new SwbNativeException($"探索の手 {a} が合法手にありません");
        }
        var cand = SwbCoreAdapter.ToCandidate(chosen.Desc, specDoc.RootElement);
        var candidates = pool.Select(p => p.Candidate).ToList();
        int index = ArenaPolicyBot.IndexOf(candidates, cand);
        // 方策だけのとき、AiRENA に通らない手なら、次に点数の高い手にする（同じ局面で聞き直すと、まだ出していない手が返る）
        for (int k = 0; _policyOnly && index < 0 && k < 16; k++)
        {
            _log($"  対応なし: {cand}。次に点数の高い手にします");
            a = _teacher.Act(env);
            chosen = acts.FirstOrDefault(x => x.Action == a) ?? throw new SwbNativeException($"方策の手 {a} が合法手にありません");
            if (chosen.Desc.GetProperty("type").GetString() == "use_extra_pp") continue;
            cand = SwbCoreAdapter.ToCandidate(chosen.Desc, specDoc.RootElement);
            index = ArenaPolicyBot.IndexOf(candidates, cand);
        }
        if (index < 0)
        {
            _log($"  対応なし: {cand} src={cand.Source} / 候補: {string.Join(", ", pool.Select(p => $"{p.Candidate.Kind}:{p.Candidate.Source}"))}");
            return -1;
        }

        // 同じ局面で手を進め、続く効果の選択も探索で決める（AiRENA には相対番号の列で送る）
        var choices = new List<int>();
        env.Step(a);
        for (int k = 0; k < 8; k++)
        {
            var opts = env.Actions();
            if (opts.Count == 0 || opts.Any(o => o.Desc.GetProperty("type").GetString() != "choose")) break;
            int c = _teacher.Act(env);
            // 取り消しは AiRENA に送れないので、方策だけのときは次に点数の高い選択にする
            for (int j = 0; _policyOnly && j < opts.Count && IsCancel(opts.First(o => o.Action == c).Desc); j++) c = _teacher.Act(env);
            var targets = opts.Where(o => !IsControl(o.Desc)).ToList();
            int rel = targets.FindIndex(o => o.Action == c);
            if (rel < 0) break; // 確定・取り消しは送らない
            choices.Add(rel);
            env.Step(c);
        }
        PlannedChoices = choices.Count > 0 ? choices : null;
        _forecast = null;
        if (chosen.Desc.GetProperty("type").GetString() != "end_turn")
        {
            try { _forecast = ($"{state.GameId}:{state.Battle.TotalTurns}", cand.ToString(), Forecast.Summary(env.View(0))); }
            catch (SwbNativeException) { } // 記録用なので、作れなければ比べない
        }
        return index;
    }

    /// <summary>方策が選んだマリガンに合う候補の番号。選べなければ null（表に任せる）。</summary>
    private int? PolicyMulligan(GameStateResponse state, GameView view, IReadOnlyList<ArenaCandidate> pool)
    {
        try
        {
            var decks = new[] { state.Battle.First, state.Battle.Second }.Select(p => p.InitialDeck.Select(c => c.CardId).ToList()).ToArray();
            var back = _teacher.PolicyMulligan(decks[0], Decks.ClassOf(decks[0]), decks[1], Decks.ClassOf(decks[1]), view.IsFirst, view.Hand.Select(h => h.CardId).ToList());
            var slots = back.Select(i => view.Hand[i].Slot).ToHashSet();
            for (int i = 0; i < pool.Count; i++)
                if (pool[i].Candidate.Kind == ActKind.Mulligan && slots.SetEquals(pool[i].Candidate.Replace ?? []))
                {
                    _log("  マリガンを方策で選びました");
                    return i;
                }
            _log("  方策のマリガンが候補にありません。表で選びます");
        }
        catch (SwbNativeException e)
        {
            _log($"  方策のマリガンに失敗: {e.Message}。表で選びます");
        }
        return null;
    }

    private static bool IsCancel(JsonElement desc) =>
        IsControl(desc) && desc.GetProperty("option").GetProperty("option_id").GetString()!.EndsWith("cancel");

    private static bool IsControl(JsonElement desc)
    {
        if (!desc.TryGetProperty("option", out var o) || !o.TryGetProperty("option_id", out var id)) return false;
        string s = id.GetString() ?? "";
        return s.EndsWith(":confirm") || s.EndsWith(":cancel") || s == "confirm" || s == "cancel";
    }

    public void Dispose() => _teacher.Dispose();
}
