using System.Text.Json;
using SwbAi.Arena;
using SwbAi.Core;

namespace SwbAi.Policy;

/// <summary>
/// BC 方策で手番の行動を選ぶ Bot。
/// 1. AiRENA の state を LiveSpec に組み立てる（LiveSpecBuilder）
/// 2. swb_ffi で swb-core の局面に戻し、V4 観測と合法手を得る
/// 3. ONNX モデルのロジットが高い順に、AiRENA の合法手と対応が取れる最初の手を選ぶ
/// マリガン・効果の対象選び・局面を作れなかったときは RuleBot に任せる。
/// </summary>
public sealed class ArenaPolicyBot(PolicyModel model, CardDb cards, Action<string>? log = null) : IArenaBot
{
    private readonly RuleBot _fallback = new(cards);
    private readonly Action<string> _log = log ?? (_ => { });

    public string Name => "policy";

    public int PolicyMoves { get; private set; }
    public int FallbackMoves { get; private set; }
    public int ReducedSpecMoves { get; private set; }

    public int Choose(GameView view, IReadOnlyList<Candidate> candidates) => _fallback.Choose(view, candidates);

    public int ChooseArena(GameStateResponse state, GameView view, IReadOnlyList<ArenaCandidate> pool)
    {
        if (view.Phase == Phase.Main && pool.All(c => c.Candidate.Kind != ActKind.Mulligan))
        {
            var ranked = RankFromArena(state);
            if (ranked is not null)
            {
                foreach (var c in ranked)
                {
                    int i = IndexOf(pool.Select(p => p.Candidate).ToList(), c);
                    if (i >= 0)
                    {
                        PolicyMoves++;
                        return i;
                    }
                }
                _log("  方策の手が AiRENA の合法手と対応しませんでした。RuleBot で選びます");
            }
        }
        FallbackMoves++;
        return _fallback.Choose(view, pool.Select(p => p.Candidate).ToList());
    }

    /// <summary>AiRENA の state から、方策の好む順に並べた候補を返す。局面を作れなければ null。</summary>
    public List<Candidate>? RankFromArena(GameStateResponse state)
    {
        foreach (var opt in new[] { new LiveSpecBuilder.Options(), new LiveSpecBuilder.Options(false, false, false) })
        {
            try
            {
                var spec = LiveSpecBuilder.Build(state, cards, opt);
                var r = Rank(spec);
                if (!opt.History) ReducedSpecMoves++;
                return r;
            }
            catch (SwbNativeException e)
            {
                _log($"  局面の組み立てに失敗（{(opt.History ? "履歴あり" : "履歴なし")}）: {e.Message}");
            }
        }
        return null;
    }

    /// <summary>LiveSpec JSON から、方策の好む順に並べた候補を返す（swb-core の合法手だけ）。</summary>
    public List<Candidate> Rank(string specJson)
    {
        var ev = SwbNative.LiveEval(specJson);
        var logits = model.Logits(ev.Obs);
        using var spec = JsonDocument.Parse(specJson);
        return ev.Actions
            .OrderByDescending(a => logits[a.Action])
            .Select(a => SwbCoreAdapter.ToCandidate(a.Desc, spec.RootElement))
            .ToList();
    }

    /// <summary>swb-core の候補 c と同じ手を、AiRENA の候補一覧から探す。</summary>
    public static int IndexOf(IReadOnlyList<Candidate> pool, Candidate c)
    {
        for (int i = 0; i < pool.Count; i++)
        {
            var p = pool[i];
            if (p.Kind != c.Kind) continue;
            bool same = c.Kind switch
            {
                ActKind.EndTurn => true,
                ActKind.AttackFollower => p.Source == c.Source && p.Target == c.Target,
                ActKind.Mulligan or ActKind.Choose or ActKind.ExtraPp => false,
                _ => p.Source == c.Source,
            };
            if (same) return i;
        }
        // AiRENA は手札の同じカード（同じコスト）を1件にまとめて合法手に出すので、別の手札位置でも同じカードなら同じ手とみなす
        if (c.CardId != 0 && c.Kind is not (ActKind.EndTurn or ActKind.AttackFollower or ActKind.AttackLeader or ActKind.Mulligan or ActKind.Choose or ActKind.ExtraPp))
        {
            for (int pass = 0; pass < 2; pass++)
                for (int i = 0; i < pool.Count; i++)
                {
                    var p = pool[i];
                    if (p.Kind == c.Kind && p.CardId == c.CardId && (pass == 1 || p.Cost == c.Cost)) return i;
                }
        }
        return -1;
    }
}
