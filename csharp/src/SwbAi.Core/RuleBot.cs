namespace SwbAi.Core;

/// <summary>
/// ルールベース Bot。1手ごとに呼ばれ、次の優先順で決める。
/// マリガン → リーサル → 展開（PP を最も多く使う組み合わせ）→ 進化 → 攻撃（有利交換・顔）→ 起動 → ターン終了。
/// 状態は持たない（毎回の局面と合法手だけで決める）。
/// </summary>
public sealed class RuleBot(CardDb cards) : IBot
{
    public const int EvolveBonus = 2;
    public const int SuperEvolveBonus = 3;
    public const int MulliganKeepMaxCost = 3;

    public string Name => "rule";

    public int Choose(GameView v, IReadOnlyList<Candidate> c)
    {
        if (c.Count == 1) return 0;
        if (c.Any(x => x.Kind == ActKind.Mulligan)) return Mulligan(v, c);
        if (c.All(x => x.Kind == ActKind.Choose)) return ChooseTarget(v, c);

        return Lethal(v, c)
            ?? Play(v, c)
            ?? Evolve(v, c)
            ?? Attack(v, c)
            ?? First(c, ActKind.Act)
            ?? ExtraPp(v, c)
            ?? First(c, ActKind.EndTurn)
            ?? FirstNot(c, ActKind.Fuse)
            ?? 0;
    }

    // ---------- マリガン ----------

    /// <summary>マリガンで残す札（カード番号 → 残す最大枚数）。null なら従来のコスト基準。</summary>
    public IReadOnlyDictionary<int, int>? MulliganKeep { get; set; }

    /// <summary>マリガンで戻す札の位置。MulliganKeep があればその表に従い、なければコスト MulliganKeepMaxCost より重い札。</summary>
    public HashSet<int> MulliganReturns(IEnumerable<HandCard> hand)
    {
        if (MulliganKeep is not { } keep) return hand.Where(h => h.Cost > MulliganKeepMaxCost).Select(h => h.Slot).ToHashSet();
        var kept = new Dictionary<int, int>();
        var back = new HashSet<int>();
        foreach (var h in hand.OrderBy(h => h.Slot))
        {
            int n = kept.GetValueOrDefault(h.CardId);
            if (n < keep.GetValueOrDefault(h.CardId)) kept[h.CardId] = n + 1;
            else back.Add(h.Slot);
        }
        return back;
    }

    /// <summary>MulliganReturns の札を戻す手に、最も近い候補を選ぶ。</summary>
    private int Mulligan(GameView v, IReadOnlyList<Candidate> c)
    {
        var want = MulliganReturns(v.Hand);
        int best = 0, bestDist = int.MaxValue;
        for (int i = 0; i < c.Count; i++)
        {
            if (c[i].Kind != ActKind.Mulligan) continue;
            var r = c[i].Replace ?? [];
            int dist = r.Count(s => !want.Contains(s)) + want.Count(s => !r.Contains(s));
            if (dist < bestDist) (best, bestDist) = (i, dist);
        }
        return best;
    }

    // ---------- リーサル ----------

    private int? Lethal(GameView v, IReadOnlyList<Candidate> c)
    {
        var faceIdx = Indices(c, ActKind.AttackLeader);
        var attackers = faceIdx.Select(i => c[i].Source).Distinct().Select(v.MyUnit).OfType<Unit>().ToList();
        int dmg = attackers.Sum(u => u.Attack);
        int life = v.Opp.Life;

        if (faceIdx.Count > 0 && dmg >= life)
            return faceIdx.MaxBy(i => v.MyUnit(c[i].Source)?.Attack ?? 0);

        // 疾走フォロワーを出せば届くなら出す
        foreach (var i in PlayIndices(c))
        {
            var info = cards.Get(c[i].CardId);
            if (info is { Type: CardType.Follower } && info.Keywords.HasFlag(Kw.Storm) && dmg + info.Attack >= life)
                return i;
        }

        // 顔を殴れるフォロワーを進化させれば届くなら進化する（足りる方で、進化を優先）
        var attackerSlots = attackers.Select(u => u.Slot).ToHashSet();
        foreach (var (kind, bonus) in new[] { (ActKind.Evolve, EvolveBonus), (ActKind.SuperEvolve, SuperEvolveBonus) })
        {
            foreach (var i in Indices(c, kind))
                if (c[i].Source is int s && attackerSlots.Contains(s) && dmg + bonus >= life)
                    return i;
        }
        return null;
    }

    // ---------- 展開 ----------

    private static readonly ActKind[] PlayKinds = [ActKind.Play, ActKind.PlayEnhanced, ActKind.PlayAccelerate, ActKind.PlayCrystallize];

    private static List<int> PlayIndices(IReadOnlyList<Candidate> c) =>
        Enumerable.Range(0, c.Count).Where(i => PlayKinds.Contains(c[i].Kind)).ToList();

    /// <summary>手札1枚につき1つの出し方を選び、PP 内で価値の合計が最大になる組を探して、その中で一番重いカードから出す。</summary>
    private int? Play(GameView v, IReadOnlyList<Candidate> c)
    {
        var plays = PlayIndices(c);
        if (plays.Count == 0) return null;
        int pp = Math.Max(v.Me.Pp, plays.Max(i => c[i].Cost));

        var groups = plays.GroupBy(i => c[i].Source ?? -1 - i).Select(g => g.ToList()).ToList();
        // dp[p] = (価値, 選んだ添字の列)
        var dp = new (double Value, List<int> Picks)[pp + 1];
        for (int p = 0; p <= pp; p++) dp[p] = (0, []);
        foreach (var g in groups)
        {
            var next = ((double, List<int>)[])dp.Clone();
            foreach (var i in g)
            {
                int cost = Math.Max(0, c[i].Cost);
                double val = PlayValue(c[i]);
                for (int p = cost; p <= pp; p++)
                {
                    var prev = dp[p - cost];
                    if (prev.Value + val > next[p].Item1)
                        next[p] = (prev.Value + val, [.. prev.Picks, i]);
                }
            }
            dp = next;
        }
        var bestSet = dp.MaxBy(d => d.Value).Picks;
        if (bestSet.Count == 0) return null;
        return bestSet.OrderByDescending(i => c[i].Cost).ThenByDescending(i => PlayValue(c[i])).First();
    }

    private double PlayValue(Candidate x)
    {
        double v = x.Cost + 0.1;
        v += x.Kind switch
        {
            ActKind.PlayEnhanced => 1.0,
            ActKind.PlayAccelerate or ActKind.PlayCrystallize => -0.5,
            _ => 0,
        };
        if (cards.Get(x.CardId) is { Type: CardType.Follower }) v += 0.2;
        return v;
    }

    // ---------- 進化 ----------

    private int? Evolve(GameView v, IReadOnlyList<Candidate> c)
    {
        int? best = null;
        double bestScore = 0;
        foreach (var (kind, bonus, baseScore) in new[] { (ActKind.Evolve, EvolveBonus, 1.0), (ActKind.SuperEvolve, SuperEvolveBonus, 0.5) })
        {
            foreach (var i in Indices(c, kind))
            {
                if (v.MyUnit(c[i].Source) is not Unit u || u.IsAmulet) continue;
                var evolved = u with { Attack = u.Attack + bonus, Hp = u.Hp + bonus, MaxHp = u.MaxHp + bonus, Evolved = true, SuperEvolved = kind == ActKind.SuperEvolve };
                double before = v.Opp.Board.Where(t => !t.IsAmulet).Select(t => TradeScore(u, t)).DefaultIfEmpty(0).Max();
                double after = v.Opp.Board.Where(t => !t.IsAmulet).Select(t => TradeScore(evolved, t)).DefaultIfEmpty(0).Max();
                double score = baseScore + Math.Max(0, after - before) + 0.1 * (u.Attack + u.Hp);
                if (score > bestScore) (best, bestScore) = (i, score);
            }
        }
        return best;
    }

    // ---------- 攻撃 ----------

    private int? Attack(GameView v, IReadOnlyList<Candidate> c)
    {
        int? best = null;
        double bestScore = 0;
        double faceWeight = v.Opp.Life <= 8 ? 3.0 : 1.0;
        for (int i = 0; i < c.Count; i++)
        {
            if (v.MyUnit(c[i].Source) is not Unit a) continue;
            double score = c[i].Kind switch
            {
                ActKind.AttackLeader => a.Attack * faceWeight,
                ActKind.AttackFollower when v.OppUnit(c[i].Target) is Unit t => TradeScore(a, t),
                _ => double.NegativeInfinity,
            };
            if (score > bestScore) (best, bestScore) = (i, score);
        }
        return best;
    }

    /// <summary>a が t を攻撃したときの価値。0 以下ならしない。</summary>
    public static double TradeScore(Unit a, Unit t)
    {
        if (t.IsAmulet) return double.NegativeInfinity;
        bool kills = (a.Attack >= t.Hp || a.Has(Kw.Bane)) && !t.Has(Kw.Barrier) && a.Attack > 0;
        bool survives = a.SuperEvolved || a.Has(Kw.Barrier) || (t.Attack < a.Hp && !t.Has(Kw.Bane));
        double guard = t.Has(Kw.Guard) ? 3 : 0;
        if (kills && survives) return 10 + t.Threat + guard;
        if (kills) return t.Threat - a.Threat + guard;
        return t.Has(Kw.Guard) && survives ? 0.5 : -1;
    }

    // ---------- 追加 PP ----------

    private int? ExtraPp(GameView v, IReadOnlyList<Candidate> c)
    {
        var i = First(c, ActKind.ExtraPp);
        if (i is null || PlayIndices(c).Count > 0) return null;
        bool boardFree = v.Me.Board.Count < 5;
        return boardFree && v.Hand.Any(h => h.Cost == v.Me.Pp + 1 && cards.Get(h.CardId) is { Type: CardType.Follower }) ? i : null;
    }

    // ---------- 効果の対象選択 ----------

    private int ChooseTarget(GameView v, IReadOnlyList<Candidate> c)
    {
        int best = 0;
        double bestScore = double.NegativeInfinity;
        for (int i = 0; i < c.Count; i++)
        {
            var t = c[i].Choice;
            double s = t switch
            {
                null => 0,
                { Zone: ChoiceZone.Confirm } => 5,
                { Zone: ChoiceZone.Board, Mine: false } => (v.OppUnit(t.Slot)?.Threat ?? 0) + 10,
                { Zone: ChoiceZone.Board, Mine: true } => v.MyUnit(t.Slot)?.Threat ?? 0,
                { Zone: ChoiceZone.Leader, Mine: false } => 9,
                { Zone: ChoiceZone.Hand, Mine: true } => -(cards.Get(t.CardId ?? 0)?.Cost ?? 0),
                _ => 0,
            };
            if (t?.Label is string l && (l.Contains("取消") || l.Contains("キャンセル"))) s = -100;
            if (s > bestScore) (best, bestScore) = (i, s);
        }
        return best;
    }

    // ---------- 補助 ----------

    private static List<int> Indices(IReadOnlyList<Candidate> c, ActKind k) =>
        Enumerable.Range(0, c.Count).Where(i => c[i].Kind == k).ToList();

    private static int? First(IReadOnlyList<Candidate> c, ActKind k)
    {
        for (int i = 0; i < c.Count; i++) if (c[i].Kind == k) return i;
        return null;
    }

    private static int? FirstNot(IReadOnlyList<Candidate> c, ActKind k)
    {
        for (int i = 0; i < c.Count; i++) if (c[i].Kind != k) return i;
        return null;
    }
}
