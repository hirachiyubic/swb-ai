using System.Text.RegularExpressions;
using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>Bot に渡す合法手1つと、それを送るための元の LegalAction の組。</summary>
public sealed record ArenaCandidate(Candidate Candidate, LegalAction Source, IReadOnlyList<int>? ReturnIndices = null);

/// <summary>SV AiRENA の本人視点 state を GameView / Candidate に変換し、選んだ手を送信形式に戻す。</summary>
public static partial class ArenaAdapter
{
    public static GameView ToView(GameStateResponse s, CardDb cards)
    {
        var me = s.YourSeat == 0 ? s.Battle.First : s.Battle.Second;
        var opp = s.YourSeat == 0 ? s.Battle.Second : s.Battle.First;
        var hand = (me.Hand ?? []).Select((h, i) => new HandCard(i, h.Card.CardId, HandCost(h, cards))).ToList();
        var phase = s.Status == "finished" || s.Phase == "finished" ? Phase.Finished
            : s.Phase.StartsWith("mulligan") ? Phase.Mulligan
            : Phase.Main;
        return new GameView(phase, s.Battle.TotalTurns, s.YourSeat == 0, ToSide(me, hand.Count), ToSide(opp, opp.HandCount), hand);
    }

    public static int HandCost(HandCardDto h, CardDb cards) =>
        Math.Max(0, (cards.Get(h.Card.CardId)?.Cost ?? 0) + h.CostModifier + h.TempCostDelta);

    private static Side ToSide(PlayerState p, int handCount)
    {
        var board = p.Board.Select((b, i) => b.Type == "amulet"
            ? new Unit(i, b.Card.CardId, true, 0, 0, 0, (Kw)b.Keywords, Countdown: b.Countdown)
            : new Unit(i, b.Card.CardId, false, b.Attack, b.MaxDefense - b.Damage, b.MaxDefense,
                (Kw)b.Keywords | (b.CantAttack ? Kw.CantAttack : Kw.None), b.IsEvolved, b.IsSuperEvolved)).ToList();
        return new Side(p.Life, p.Pp, p.MaxPp, p.Ep, p.Sep, p.EvolvedThisTurn, board, handCount, p.DeckCount);
    }

    /// <summary>
    /// legalActions を Bot の候補に変換する。ExtraPp は自動消費で送れないので除く。
    /// マリガンが1件だけで choices に複数の位置がある場合は、その部分集合をすべて候補にする。
    /// </summary>
    public static List<ArenaCandidate> ToCandidates(GameStateResponse s, GameView v, CardDb cards)
    {
        var list = new List<ArenaCandidate>();
        var mulligans = s.LegalActions.Where(a => a.ActionType == "mulligan").ToList();
        if (mulligans.Count == 1 && (mulligans[0].Choices?.Count ?? 0) > 0)
        {
            var pos = mulligans[0].Choices!;
            for (int mask = 0; mask < 1 << pos.Count; mask++)
            {
                var r = Enumerable.Range(0, pos.Count).Where(b => (mask >> b & 1) == 1).Select(b => pos[b]).ToList();
                list.Add(new ArenaCandidate(new Candidate(ActKind.Mulligan, Replace: r, Label: "mulligan " + string.Join(",", r)), mulligans[0], r));
            }
        }
        foreach (var a in s.LegalActions)
        {
            if (a.ActionType == "mulligan")
            {
                if (mulligans.Count == 1 && (a.Choices?.Count ?? 0) > 0) continue;
                var r = a.Choices ?? [];
                list.Add(new ArenaCandidate(new Candidate(ActKind.Mulligan, Replace: r, Label: a.Label), a, r));
            }
            else if (a.ActionType == "end_turn")
            {
                list.Add(new ArenaCandidate(new Candidate(ActKind.EndTurn, Label: a.Label), a));
            }
            else if (a.ActionType == "move" && ToMove(a, v) is Candidate c)
            {
                list.Add(new ArenaCandidate(c, a));
            }
        }
        return list;
    }

    private static Candidate? ToMove(LegalAction a, GameView v)
    {
        int card = a.CardId ?? 0;
        int handCost = v.HandAt(a.Index)?.Cost ?? 0;
        return a.MoveKind switch
        {
            "Play" => new Candidate(ActKind.Play, a.Index, CardId: card, Cost: handCost, Label: a.Label),
            "PlayEnhanced" => new Candidate(ActKind.PlayEnhanced, a.Index, CardId: card, Cost: LabelCost(a.Label, v.Me.Pp) ?? v.Me.Pp, Label: a.Label),
            "PlayAsAccelerate" => new Candidate(ActKind.PlayAccelerate, a.Index, CardId: card, Cost: LabelCost(a.Label, v.Me.Pp) ?? Math.Min(handCost, v.Me.Pp), Label: a.Label),
            "PlayAsAmulet" => new Candidate(ActKind.PlayCrystallize, a.Index, CardId: card, Cost: LabelCost(a.Label, v.Me.Pp) ?? Math.Min(handCost, v.Me.Pp), Label: a.Label),
            "Fuse" => new Candidate(ActKind.Fuse, a.Index, a.Target, card, Label: a.Label),
            "Act" => new Candidate(ActKind.Act, a.Index, CardId: card, Label: a.Label),
            "Evolve" => new Candidate(ActKind.Evolve, a.Index, CardId: card, Label: a.Label),
            "SuperEvolve" => new Candidate(ActKind.SuperEvolve, a.Index, CardId: card, Label: a.Label),
            "Attack" => new Candidate(ActKind.AttackFollower, a.Index, a.Target, card, Label: a.Label),
            "AttackLeader" => new Candidate(ActKind.AttackLeader, a.Index, CardId: card, Label: a.Label),
            _ => null, // ExtraPp など送れないもの
        };
    }

    /// <summary>ラベル末尾の数字を、特殊プレイのコストとして読む（PP 以下のときだけ）。読めなければ null。</summary>
    private static int? LabelCost(string label, int pp)
    {
        var m = TrailingNumber().Match(label);
        return m.Success && int.TryParse(m.Groups[1].Value, out var n) && n <= pp ? n : null;
    }

    [GeneratedRegex(@"(\d+)\D*$")]
    private static partial Regex TrailingNumber();

    /// <summary>送信リクエストの土台（choices と returnIndices は呼び出し側が入れる）。</summary>
    public static SubmitActionRequest ToRequest(ArenaCandidate c, int seq)
    {
        var a = c.Source;
        var req = new SubmitActionRequest { ExpectedSeq = seq, ActionType = a.ActionType };
        if (a.ActionType == "mulligan")
        {
            req.ReturnIndices = [.. c.ReturnIndices ?? a.Choices ?? []];
        }
        else if (a.ActionType == "move")
        {
            req.MoveKind = a.MoveKind;
            req.Index = a.Index;
            req.CardId = a.CardId;
            req.Target = a.Target;
            req.TargetCardId = a.TargetCardId;
        }
        return req;
    }

    private static string? HintAction(string? moveKind) => moveKind switch
    {
        "Play" => "play",
        "PlayEnhanced" => "enhance",
        "PlayAsAccelerate" => "accelerate",
        "PlayAsAmulet" => "crystallize",
        "Evolve" => "evolve",
        "SuperEvolve" => "super_evolve",
        "Act" => "activate",
        _ => null,
    };

    /// <summary>
    /// 先頭の選択（a.Choices）を Bot に渡す候補にする。選択ヒント表で対象の種類が分かり、
    /// 盤面・手札から組み立てた候補の数が choices の数と一致したときだけ、中身（位置・カード）付きにする。
    /// それ以外は中身なし（Zone=Unknown）の候補になり、RuleBot は先頭を選ぶ。
    /// </summary>
    public static List<Candidate> ChoiceCandidates(LegalAction a, GameView v, ChoiceHints hints)
    {
        var nums = a.Choices ?? [];
        List<Candidate> Opaque() => nums.Select(n => new Candidate(ActKind.Choose,
            Choice: new ChoiceTarget(ChoiceZone.Unknown, null, null, null, $"#{n}"), Label: $"#{n}")).ToList();

        if (HintAction(a.MoveKind) is not string act || hints.Get(act, a.CardId ?? 0) is not ChoiceKind kind) return Opaque();

        var options = new List<List<ChoiceTarget>>();
        switch (kind)
        {
            case ChoiceKind.OwnHand:
                options.Add(v.Hand.Where(h => h.Slot != a.Index).Select(h => new ChoiceTarget(ChoiceZone.Hand, true, h.Slot, h.CardId)).ToList());
                options.Add(v.Hand.Select(h => new ChoiceTarget(ChoiceZone.Hand, true, h.Slot, h.CardId)).ToList());
                break;
            case ChoiceKind.OppBoard:
                options.Add(v.Opp.Board.Where(u => !u.IsAmulet && !u.Has(Kw.Ambush)).Select(u => Board(u, false)).ToList());
                options.Add(v.Opp.Board.Where(u => !u.IsAmulet).Select(u => Board(u, false)).ToList());
                options.Add(v.Opp.Board.Select(u => Board(u, false)).ToList());
                break;
            case ChoiceKind.OwnBoard:
                bool fromBoard = a.MoveKind is "Evolve" or "SuperEvolve" or "Act";
                options.Add(v.Me.Board.Where(u => !u.IsAmulet && !(fromBoard && u.Slot == a.Index)).Select(u => Board(u, true)).ToList());
                options.Add(v.Me.Board.Where(u => !u.IsAmulet).Select(u => Board(u, true)).ToList());
                options.Add(v.Me.Board.Select(u => Board(u, true)).ToList());
                break;
        }
        var match = options.FirstOrDefault(o => o.Count == nums.Count);
        if (match is null) return Opaque();
        return match.Select((t, i) => new Candidate(ActKind.Choose, Choice: t with { Label = $"#{nums[i]}" }, Label: $"#{nums[i]} {t.Zone}{(t.Mine == true ? "(自分)" : "(相手)")} {t.CardId}")).ToList();

        static ChoiceTarget Board(Unit u, bool mine) => new(ChoiceZone.Board, mine, u.Slot, u.CardId);
    }

    /// <summary>
    /// 効果の選択番号の送り方を、試す順に並べる。SV AiRENA は先頭の選択候補しか教えないため、
    /// 400 invalid_choices が返ったら後続の選択として 0 を足して再送する。
    /// </summary>
    public static List<List<int>?> ChoiceAttempts(LegalAction a, int firstPick, int maxExtra = 3)
    {
        var attempts = new List<List<int>?>();
        if (a.ActionType != "move") return [null];
        var first = a.Choices;
        List<int> baseList;
        if (first is null || first.Count == 0)
        {
            attempts.Add(null);
            baseList = [];
        }
        else if (first.Count == 1)
        {
            attempts.Add(null);
            baseList = [first[0]];
            attempts.Add([.. baseList]);
        }
        else
        {
            baseList = [first[Math.Clamp(firstPick, 0, first.Count - 1)]];
            attempts.Add([.. baseList]);
        }
        for (int k = 1; k <= maxExtra; k++)
            attempts.Add([.. baseList, .. Enumerable.Repeat(0, k)]);
        return attempts;
    }
}
