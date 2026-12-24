using System.Text.Json.Nodes;
using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>
/// SV AiRENA の本人視点 state を swb-core の LiveSpec（観察者 = me の公開局面 JSON）に組み立てる。
/// swb_ffi がこれを swb-core の局面に戻し、BC モデルの入力（V4 観測）と合法手を作る。
///
/// AiRENA が返さない情報（墓場の中身、効果による召喚・手札追加の履歴など）は省くか近似する。
/// 近似の影響は selfplay/arena_sim.py の検証で測っている（README 参照）。
/// </summary>
public static class LiveSpecBuilder
{
    // AiRENA の keywords ビット → swb-core の実行時キーワード名
    private static readonly (int Bit, string Name)[] KwNames =
    [
        (1, "守护"), (2, "疾驰"), (4, "突进"), (8, "必杀"), (16, "吸血"),
        (32, "屏障"), (128, "灵气"), (256, "威慑"), (512, "潜行"),
    ];

    private static readonly HashSet<string> PlayKinds = ["Play", "PlayEnhanced", "PlayAsAmulet", "PlayAsAccelerate"];

    /// <summary>証拠を数えるアミュレット（理想郷・ニーゲルヘリア、神域の物証）。swb_bundle.json で「证据」を持つカード。</summary>
    private static readonly HashSet<int> ClueCards = [11003210, 90001210];

    public sealed record Options(bool History = true, bool Destroyed = true, bool Graveyard = true, bool Crests = true, bool PublicHand = true, bool Fusions = true);

    public static string Build(GameStateResponse s, CardDb cards, Options? options = null) =>
        BuildNode(s, cards, options).ToJsonString();

    public static JsonObject BuildNode(GameStateResponse s, CardDb cards, Options? options = null)
    {
        var o = options ?? new Options();
        int mySeat = s.YourSeat;
        var me = mySeat == 0 ? s.Battle.First : s.Battle.Second;
        var opp = mySeat == 0 ? s.Battle.Second : s.Battle.First;
        return new JsonObject
        {
            ["seed"] = 0,
            ["turn"] = me.TurnCount + opp.TurnCount,
            ["first"] = mySeat == 0 ? 0 : 1,
            ["me"] = Side(s, me, mySeat, true, cards, o),
            ["opp"] = Side(s, opp, 1 - mySeat, false, cards, o),
        };
    }

    /// <summary>席 seat の手番 n 回目が、通算で何ターン目か（先攻1ターン目 = 1）。</summary>
    private static int GlobalTurn(int seat, int playerTurn) => Math.Max(0, seat == 0 ? 2 * playerTurn - 1 : 2 * playerTurn);

    private static JsonObject Side(GameStateResponse s, PlayerState p, int seat, bool isMe, CardDb cards, Options o)
    {
        int curTurn = GlobalTurn(seat, p.TurnCount);
        var d = new JsonObject
        {
            ["class_id"] = ClassOf(p.InitialDeck.Concat(p.PublicSpent).Concat(p.Board.Select(b => b.Card)).Concat((p.Hand ?? []).Select(h => h.Card)).ToList(), cards),
            ["hp"] = p.Life,
            ["max_hp"] = p.MaxLife,
            ["pp"] = p.Pp,
            ["max_pp"] = p.MaxPp,
            ["evo"] = p.Ep,
            ["super_evo"] = p.Sep,
            ["turns_started"] = p.TurnCount,
            ["evolved_this_turn"] = p.EvolvedThisTurn,
            ["cards_played_this_turn"] = p.Combo,
            ["cooperation"] = p.Rally,
            ["shadows"] = p.GraveyardCount,
            ["deck_count"] = p.DeckCount,
            ["initial_deck_size"] = p.InitialDeck.Count,
            ["deck_list"] = Ids(p.InitialDeck.Select(c => c.CardId)),
            ["follower_leader_attacks_this_turn"] = p.AttackedLeaderThisTurn ? 1 : 0,
            ["follower_leader_attacks_last_turn"] = p.AttackedLeaderPrevTurn ? 1 : 0,
        };

        // エクストラPP（後攻のみ）。uses は使い切った回数、pending は起動したがまだ払っていない状態
        int uses = (p.ExtraPpEarlyUsed ? 1 : 0) + (p.ExtraPpLateUsed ? 1 : 0);
        bool pending = p.ExtraPpUsedThisTurn && !p.ExtraPpSpentThisTurn;
        // 1～5ターン目に1回、6ターン目以降に1回。前半で使わなかった分は後半に持ち越さない（swb-core と同じ）
        bool avail = p.IsSecond && !p.ExtraPpUsedThisTurn
            && (p.TurnCount < 6 ? !p.ExtraPpEarlyUsed : !p.ExtraPpLateUsed && (p.ExtraPpEarlyUsed || uses == 0));
        d["extra_pp_available"] = avail;
        d["extra_pp_uses"] = uses;
        if (p.ExtraPpUsedThisTurn) d["extra_pp_active"] = true;
        if (pending) d["extra_pp_pending"] = true;

        var fused = o.Fusions ? FusedInHand(s.ActionHistory, seat) : [];
        List<int> handIds;
        if (isMe)
        {
            var hand = p.Hand ?? [];
            handIds = [.. hand.Select(h => h.Card.CardId)];
            d["hand"] = Ids(hand.Select(h => h.Card.CardId));
            var info = new JsonArray();
            foreach (var h in hand)
            {
                var c = cards.Get(h.Card.CardId);
                var hi = new JsonObject { ["cost"] = ArenaAdapter.HandCost(h, cards), ["spellboost"] = h.Boosts };
                if (h.FusedThisTurn) hi["fusion_used"] = true;
                if (c is { Type: CardType.Follower } && (h.AtkMod != 0 || h.DefMod != 0))
                {
                    hi["atk"] = Math.Max(0, c.Attack + h.AtkMod);
                    hi["hp"] = Math.Max(1, c.Life + h.DefMod);
                }
                info.Add(hi);
            }
            d["hand_info"] = info;
            d["hand_hidden"] = 0;
            d["deck"] = Ids((p.Deck ?? []).Select(x => x.Card.CardId).OrderBy(x => x));
        }
        else
        {
            // 相手の手札のうち、公開されたと分かっている札（場から戻った札など）と、融合したので持っていると分かる札
            var known = o.PublicHand ? (p.PublicHand ?? []).Take(p.HandCount).Select(h => h.Card.CardId).ToList() : [];
            foreach (var g in fused.GroupBy(f => f.Card))
                for (int i = known.Count(c => c == g.Key); i < g.Count() && known.Count < p.HandCount; i++) known.Add(g.Key);
            handIds = known;
            d["hand"] = Ids(known);
            d["hand_hidden"] = p.HandCount - known.Count;
        }

        AddFusions(d, fused, handIds, isMe ? p.Hand : null, p.TurnCount);
        d["board"] = Board(p, cards, GrantedAttackers(s.ActionHistory, seat), GabrielCounts(s.ActionHistory, seat, cards),
            isMe ? [.. s.LegalActions.Where(a => a.MoveKind is "Attack" or "AttackLeader").Select(a => a.Index ?? -1)] : []);
        if (o.Crests) AddCrests(d, p);

        // プレイ履歴: actionHistory があればプレイ順とターン、なければ publicSpent（順不同）
        var played = new List<(int Card, int Turn)>();
        bool superEvolvedNow = false;
        int evolvedMatch = 0;
        var attackers = new JsonArray();
        var activated = new JsonArray(); // このターンにアクトした札。「ノー・ライフの問答」などが見る
        if (s.ActionHistory is { } hist)
        {
            foreach (var e in hist.Where(e => e.Seat == seat && e.ActionType == "move"))
            {
                int t = GlobalTurn(seat, e.PlayerTurnCount);
                bool now = e.PlayerTurnCount == p.TurnCount;
                if (e.MoveKind is string mk && PlayKinds.Contains(mk) && e.Card is { } c) played.Add((c.CardId, Math.Min(t, curTurn)));
                if (e.MoveKind is "Evolve" or "SuperEvolve") evolvedMatch++;
                if (e.MoveKind == "SuperEvolve" && now) superEvolvedNow = true;
                if (e.MoveKind is "Attack" or "AttackLeader" && now && e.Card is { } a) attackers.Add(a.CardId);
                if (e.MoveKind == "Act" && now && e.Card is { } act) activated.Add(act.CardId);
            }
        }
        else
        {
            played.AddRange(p.PublicSpent.Select(c => (c.CardId, curTurn)));
        }
        if (superEvolvedNow) d["super_evolved_this_turn"] = true;
        if (evolvedMatch > 0) d["followers_evolved_this_match"] = evolvedMatch;
        if (attackers.Count > 0) d["attackers_this_turn"] = attackers;
        if (activated.Count > 0) d["amulets_activated_this_turn"] = activated;
        d["played"] = Ids(played.Select(x => x.Card));

        // 場に出たフォロワー（プレイで出したものだけ分かる）
        var entered = played.Where(x => cards.Get(x.Card) is { Type: CardType.Follower }).ToList();
        if (s.ActionHistory is not null)
        {
            // 加速（スペルとして使用）・結晶（アミュレットとして使用）はフォロワーの登場ではない
            var specials = s.ActionHistory.Where(e => e.Seat == seat && e.MoveKind is "PlayAsAccelerate" or "PlayAsAmulet").Select(e => e.Card?.CardId ?? 0).ToList();
            foreach (var sp in specials)
            {
                int i = entered.FindIndex(x => x.Card == sp);
                if (i >= 0) entered.RemoveAt(i);
            }
        }
        d["entered"] = Ids(entered.Select(x => x.Card));
        if (o.History && s.ActionHistory is not null)
        {
            var cardsEv = new JsonArray();
            foreach (var (card, turn) in played) cardsEv.Add(new JsonObject { ["card"] = card, ["kind"] = 1, ["turn"] = turn });
            var entries = new JsonArray();
            foreach (var (_, turn) in entered) entries.Add(new JsonObject { ["turn"] = turn, ["cause"] = "play" });
            d["public_history"] = new JsonObject { ["cards"] = cardsEv, ["entries"] = entries };
        }

        // 破壊されたフォロワー。destroyedCountAtTurnStart より前は前のターン以前、後はこのターン
        if (o.Destroyed)
        {
            var destroyed = new JsonArray();
            for (int i = 0; i < p.DestroyedFollowers.Count; i++)
            {
                int t = i < DestroyedAtTurnStart(p) ? Math.Max(1, curTurn - 1) : Math.Max(1, curTurn);
                destroyed.Add(new JsonObject { ["card"] = p.DestroyedFollowers[i].CardId, ["turn"] = t, ["cause"] = "combat" });
            }
            d["destroyed"] = destroyed;
        }

        // 墓場（中身は返らないので、使ったスペルと破壊されたフォロワーで近似）
        if (o.Graveyard)
        {
            var gy = played.Where(x => cards.Get(x.Card) is { Type: CardType.Spell }).Select(x => x.Card)
                .Concat(p.DestroyedFollowers.Select(c => c.CardId));
            d["graveyard"] = Ids(gy);
        }
        return d;
    }

    /// <summary>
    /// 融合したあとも手札に残るカードと、その素材の代わりに渡すカード。AiRENA は素材が何かを返さないが、swb-core は
    /// 自分の素材にカード番号を求めるので、条件に合う1枚で埋める。効果は「融合したか」と枚数しか見ない。
    /// </summary>
    private static readonly Dictionary<int, int> FusionStandIn = new()
    {
        [11072310] = 90001210, [11073310] = 90001210, [11074110] = 90001210, // ネメシス：アミュレット
        [10933110] = 90001210, [10934110] = 90001210,                         // ウィッチ：何でもよい
        [10213310] = 10011110,                                                // エルフのカード
        [10323310] = 90021310, [10324110] = 90021310,                         // 財宝
    };

    /// <summary>融合した手札1枚。Sequences は素材ごとの「何番目の融合か」。</summary>
    private sealed record FusedCard(int Card, List<int> Sequences)
    {
        public int LastTurn { get; set; }
    }

    /// <summary>
    /// 公開行動履歴から、融合したあとまだ使っていない手札を数える。履歴にはどの1枚に融合したかが出ないので、
    /// 「1枚につき1ターンに1回」の決まりから、同じターンの2回目以降は別の1枚と見なす。
    /// 使ったときは、素材がいちばん多い札から減らす。
    /// </summary>
    private static List<FusedCard> FusedInHand(List<ActionHistoryEntry>? history, int seat)
    {
        var fused = new List<FusedCard>();
        int sequence = 0;
        foreach (var e in history ?? [])
        {
            if (e.Seat != seat || e.ActionType != "move" || e.Card is not { } card || !FusionStandIn.ContainsKey(card.CardId)) continue;
            if (e.MoveKind == "Fuse")
            {
                var f = fused.Find(x => x.Card == card.CardId && x.LastTurn != e.PlayerTurnCount);
                if (f is null) fused.Add(f = new FusedCard(card.CardId, []));
                f.LastTurn = e.PlayerTurnCount;
                for (int i = 0; i < Math.Max(1, e.FuseCount ?? 1); i++) f.Sequences.Add(++sequence);
            }
            else if (e.MoveKind is string mk && PlayKinds.Contains(mk) && fused.Where(x => x.Card == card.CardId).MaxBy(x => x.Sequences.Count) is { } used)
            {
                fused.Remove(used);
            }
        }
        return fused;
    }

    private static void AddFusions(JsonObject d, List<FusedCard> fused, List<int> hand, List<HandCardDto>? mine, int turnCount)
    {
        var fusions = new JsonArray();
        var taken = new HashSet<int>();
        foreach (var f in fused)
        {
            bool now = f.LastTurn == turnCount;
            // 自分の手札は、融合した札とこのターンに融合した札が分かるので、それに合わせる
            var slots = Enumerable.Range(0, hand.Count).Where(i => hand[i] == f.Card && !taken.Contains(i) && (mine is null || mine[i].Fused)).ToList();
            if (slots.Count == 0) continue;
            int slot = mine is null ? slots[0] : slots.OrderBy(i => mine[i].FusedThisTurn == now ? 0 : 1).First();
            taken.Add(slot);
            var materials = new JsonArray();
            foreach (int sequence in f.Sequences)
            {
                var m = new JsonObject { ["into_card"] = f.Card, ["sequence"] = sequence };
                if (mine is not null) m["card"] = FusionStandIn[f.Card];
                materials.Add(m);
            }
            var o = new JsonObject { ["zone"] = "hand", ["slot"] = slot, ["materials"] = materials };
            if (mine is null ? now : mine[slot].FusedThisTurn) o["used_this_turn"] = true;
            fusions.Add(o);
        }
        if (fusions.Count > 0) d["fusions"] = fusions;
    }

    /// <summary>クレスト（紋章と信仰）。表にないものと、同じものの2つ目以降は swb-core が受け取れないので省く。</summary>
    private static void AddCrests(JsonObject d, PlayerState p)
    {
        var emblems = new JsonArray();
        var faiths = new JsonArray();
        var seen = new HashSet<string>();
        foreach (var c in p.Crests)
        {
            if (CrestTable.Find(c.Definition) is not { } e || !seen.Add(e.Id)) continue;
            if (e.IsFaith)
            {
                faiths.Add(new JsonObject { ["id"] = e.Id, ["value"] = c.Faith });
                continue;
            }
            var o = new JsonObject { ["id"] = e.Id };
            if (c.Countdown is int cd) o["countdown"] = cd;
            if (c.UsedThisTurn && e.Once.Count > 0) o["once_per_turn_used"] = Ids(e.Once);
            emblems.Add(o);
        }
        if (emblems.Count > 0) d["emblems"] = emblems;
        if (faiths.Count > 0) d["faiths"] = faiths;
    }

    private static int DestroyedAtTurnStart(PlayerState p) => p.DestroyedCountAtTurnStart;

    /// <summary>霜天の迅雷・アルベール。9コストのエンハンスで出すと「攻撃時、相手の場全体にダメージ」を持つ。</summary>
    private const int Albert = 11124110;

    /// <summary>
    /// 出した順のアルベールが、攻撃時の全体ダメージを持つか（エンハンスで出したか）。state の場には印が出ないので履歴から決める。
    /// </summary>
    private static List<bool> GrantedAttackers(List<ActionHistoryEntry>? history, int seat) =>
        (history ?? []).Where(e => e.Seat == seat && e.Card?.CardId == Albert && e.MoveKind is ("Play" or "PlayEnhanced"))
            .Select(e => e.MoveKind == "PlayEnhanced").ToList();

    /// <summary>慈憐の祝福・ガブリエル。場にある間、ほかのフォロワーを出した1〜3枚目で、突進、守護とバリア、+3/+3 を順に付ける。</summary>
    private const int Gabriel = 11104120;

    /// <summary>出した順のガブリエルが、これまでに何枚目まで数えたか（3 で終わり）。state には出ないので履歴から数える。</summary>
    private static List<int> GabrielCounts(List<ActionHistoryEntry>? history, int seat, CardDb cards)
    {
        var counts = new List<int>();
        foreach (var e in history ?? [])
        {
            if (e.Seat != seat || e.MoveKind is not ("Play" or "PlayEnhanced") || e.Card is not { } c) continue;
            if (cards.Get(c.CardId) is not { Type: CardType.Follower }) continue;
            for (int i = 0; i < counts.Count; i++) counts[i] = Math.Min(3, counts[i] + 1);
            if (c.CardId == Gabriel) counts.Add(0);
        }
        return counts;
    }

    /// <summary>1ターンに2回以上攻撃できる札と、その回数（swb_bundle.json の attacks_per_turn）。</summary>
    private static readonly Dictionary<int, int> MultiAttack = new()
    {
        [10411110] = 2, [10614110] = 2, [10123110] = 2, [10114120] = 2, [10154120] = 3, [10924120] = 3, [11061120] = 2,
    };

    /// <summary>
    /// このターンにあと何回攻撃できるか。一度攻撃しただけで「攻撃済み」と渡すと、ベルテゾール（3回攻撃）の残りの攻撃が
    /// エンジンから見えなくなり、倒し切れる場面でターンを終えてしまう。札の効果で回数が増えた分は、AiRENA が攻撃の手を出しているかで見る。
    /// </summary>
    private static int AttacksLeft(BoardCard b, int index, HashSet<int> canAttack)
    {
        int limit = b.AbilitiesLost ? 1 : MultiAttack.GetValueOrDefault(b.Card.CardId, 1);
        return Math.Max(limit - b.AttacksThisTurn, canAttack.Contains(index) ? 1 : 0);
    }

    private static JsonArray Board(PlayerState p, CardDb cards, List<bool> albertPlays, List<int> gabrielCounts, HashSet<int> canAttack)
    {
        var board = new JsonArray();
        // 場に残っているのは新しく出したものからと見て、後ろから対応させる
        int alberts = p.Board.Count(b => b.Card.CardId == Albert), albert = 0;
        int gabriels = p.Board.Count(b => b.Card.CardId == Gabriel), gabriel = 0;
        for (int i = 0; i < p.Board.Count; i++)
        {
            var b = p.Board[i];
            if (b.Type == "amulet")
            {
                var a = new JsonObject { ["kind"] = "amulet", ["card"] = b.Card.CardId, ["activated"] = b.ActedThisTurn };
                if (b.Countdown is int cd) a["countdown"] = cd;
                // AiRENA の stackCount は土の印と証拠の両方に使われるが、swb-core では別の欄
                if (b.StackCount > 0) a[ClueCards.Contains(b.Card.CardId) ? "clue_count" : "stack"] = b.StackCount;
                board.Add(a);
                continue;
            }
            // swb-core が最初から持たせるキーワード（cards.json の intrinsic）との差分を渡す
            int intrinsic = (int)(cards.Get(b.Card.CardId)?.Intrinsic ?? Kw.None);
            var kw = new JsonArray();
            var removed = new JsonArray();
            foreach (var (bit, name) in KwNames)
            {
                if (bit is 32 or 512) continue; // バリア・潜伏は下の barrier / ambush で渡す
                bool now = (b.Keywords & bit) != 0, was = (intrinsic & bit) != 0;
                if (now && !was) kw.Add(name);
                if (!now && was) removed.Add(name);
            }
            int left = AttacksLeft(b, i, canAttack);
            var u = new JsonObject
            {
                ["kind"] = "unit",
                ["card"] = b.Card.CardId,
                ["atk"] = Math.Max(0, b.Attack),
                ["hp"] = Math.Max(1, b.MaxDefense - b.Damage),
                ["max_hp"] = Math.Max(1, b.MaxDefense),
                ["summoned_this_turn"] = b.PlayedThisTurn,
                ["attacked"] = left <= 0,
                ["evolved"] = b.IsEvolved || b.IsSuperEvolved,
                ["super_evolved"] = b.IsSuperEvolved,
                ["kw"] = kw,
                ["kw_removed"] = removed,
                ["barrier"] = (b.Keywords & 32) != 0 ? 1 : 0,
                ["ambush"] = (b.Keywords & 512) != 0,
            };
            if (b.AttacksThisTurn > 0 && left > 0) u["attacks_remaining"] = left;
            if (b.CantAttack || (b.Keywords & 8192) != 0) u["attack_restrictions"] = new JsonArray("cannot_attack");
            if (b.Card.CardId == Albert)
            {
                int play = albertPlays.Count - alberts + albert++;
                if (play >= 0 && albertPlays[play] && !b.AbilitiesLost) u["attack_ability_granted"] = true;
            }
            if (b.Card.CardId == Gabriel)
            {
                int play = gabrielCounts.Count - gabriels + gabriel++;
                if (play >= 0 && gabrielCounts[play] > 0 && !b.AbilitiesLost)
                    u["listeners"] = new JsonArray(new JsonObject { ["definition_index"] = 0, ["activations"] = gabrielCounts[play] });
            }
            if (b.AbilitiesLost) u["printed_abilities_removed"] = true;
            if (b.LastWordLost) u["last_words_removed"] = true;
            board.Add(u);
        }
        return board;
    }

    private static int ClassOf(List<CardRef> deck, CardDb cards) =>
        deck.Select(c => cards.Get(c.CardId)?.ClassId ?? 0).Where(c => c != 0)
            .GroupBy(c => c).OrderByDescending(g => g.Count()).Select(g => g.Key).FirstOrDefault();

    private static JsonArray Ids(IEnumerable<int> ids) => new([.. ids.Select(i => (JsonNode?)JsonValue.Create(i))]);
}
