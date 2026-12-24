using System.Text.Json;
using System.Text.Json.Nodes;
using SwbAi.Arena;
using SwbAi.Core;
using SwbAi.Policy;

namespace SwbAi.Tests;

public class PolicyTests
{
    private static readonly CardDb Cards = CardDb.LoadDefault();

    private static GameStateResponse State(string name) =>
        JsonSerializer.Deserialize<GameStateResponse>(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", name)), ArenaJson.Options)!;

    /// <summary>ネイティブライブラリ（native/bin の swb_ffi）が使える環境か。無ければネイティブを使うテストは中身を飛ばす。</summary>
    private static bool NativeAvailable()
    {
        try { SwbNative.EnsureLoaded(); return true; }
        catch (DllNotFoundException) { return false; }
    }

    [Fact]
    public void LiveSpec_MapsSidesHandAndBoard()
    {
        var s = State("arena_state_main.json");
        var spec = LiveSpecBuilder.BuildNode(s, Cards);
        var me = spec["me"]!;
        var opp = spec["opp"]!;
        Assert.Equal(1, (int)spec["first"]!);                      // yourSeat=1（後攻）
        Assert.Equal(3, me["hand"]!.AsArray().Count);
        Assert.Empty(opp["hand"]!.AsArray());
        Assert.Equal(4, (int)opp["hand_hidden"]!);
        Assert.Equal(7, (int)me["class_id"]!);                     // ネメシス
        // 手札コストは基本コスト + costModifier（11071110 は 2 - 1 = 1）
        Assert.Equal(1, (int)me["hand_info"]![2]!["cost"]!);
        var unit = opp["board"]![0]!;
        Assert.Equal("unit", (string)unit["kind"]!);
        Assert.Equal(1, (int)unit["hp"]!);
    }

    [Fact]
    public void LiveSpec_PlayHistoryFollowsActionHistory()
    {
        var s = State("arena_state_sim.json");
        var spec = LiveSpecBuilder.BuildNode(s, Cards);
        int mySeat = s.YourSeat;
        var plays = s.ActionHistory!.Where(e => e.Seat == mySeat && e.MoveKind is "Play" or "PlayEnhanced" or "PlayAsAmulet" or "PlayAsAccelerate")
            .Select(e => e.Card!.CardId).ToList();
        var played = spec["me"]!["played"]!.AsArray().Select(x => (int)x!).ToList();
        Assert.Equal(plays, played);
        var hist = spec["me"]!["public_history"]!;
        Assert.Equal(played, hist["cards"]!.AsArray().Select(x => (int)x!["card"]!).ToList());
        Assert.Equal(spec["me"]!["entered"]!.AsArray().Count, hist["entries"]!.AsArray().Count);
        // 履歴のターンは現在のターンを超えない
        int turn = (int)spec["turn"]!;
        Assert.All(hist["cards"]!.AsArray(), e => Assert.True((int)e!["turn"]! <= turn));
    }

    [Fact]
    public void LiveSpec_PassesClueStacksAndFusedCards()
    {
        var s = State("arena_state_sim.json");
        int opp = 1 - s.YourSeat;
        var o = opp == 0 ? s.Battle.First : s.Battle.Second;
        o.Board = [new BoardCard { Type = "amulet", Card = new CardRef { CardId = 90001210 }, StackCount = 3 },
                   new BoardCard { Type = "amulet", Card = new CardRef { CardId = 10031210 }, StackCount = 4 }];
        o.HandCount = 4;
        o.PublicHand = null;
        ActionHistoryEntry E(string kind, int card, int turn, int? count = null) => new()
        {
            Seat = opp, ActionType = "move", MoveKind = kind, PlayerTurnCount = turn, Card = new CardRef { CardId = card },
            FuseCount = count,
        };
        // 同じターンの2回目の融合は別の1枚。使った札（素材の多いほう）は手札から消える
        s.ActionHistory = [E("Fuse", 11074110, 3, 1), E("Fuse", 11074110, 3, 2), E("Fuse", 11074110, 4, 2), E("Play", 11074110, 5)];
        var side = LiveSpecBuilder.BuildNode(s, Cards)["opp"]!;
        Assert.Equal(3, (int)side["board"]![0]!["clue_count"]!);
        Assert.Null(side["board"]![0]!["stack"]);
        Assert.Equal(4, (int)side["board"]![1]!["stack"]!);
        Assert.Equal([11074110], side["hand"]!.AsArray().Select(x => (int)x!));
        Assert.Equal(3, (int)side["hand_hidden"]!);
        var f = Assert.Single(side["fusions"]!.AsArray())!;
        Assert.Equal(2, f["materials"]!.AsArray().Count);
        Assert.All(f["materials"]!.AsArray(), m => Assert.Null(m!["card"])); // 相手の素材が何かは分からない
        if (NativeAvailable()) Assert.NotEmpty(SwbNative.LiveEval(LiveSpecBuilder.Build(s, Cards)).Actions);
    }

    [Fact]
    public void IndexOf_MatchesKindsAndSlots()
    {
        var pool = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.Play, 2, CardId: 10),
            new(ActKind.AttackFollower, 0, 1),
            new(ActKind.AttackLeader, 0),
        };
        Assert.Equal(1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.Play, 2)));
        Assert.Equal(2, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.AttackFollower, 0, 1)));
        Assert.Equal(-1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.AttackFollower, 0, 0)));
        Assert.Equal(3, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.AttackLeader, 0)));
        Assert.Equal(0, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.EndTurn)));
        Assert.Equal(-1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.ExtraPp)));
    }

    [Fact]
    public void IndexOf_MapsDuplicateHandCardToTheListedCopy()
    {
        // AiRENA は同じカードの2枚目（手札位置3）を合法手に出さない
        var pool = new List<Candidate>
        {
            new(ActKind.EndTurn),
            new(ActKind.Play, 0, CardId: 42, Cost: 2),
            new(ActKind.Play, 1, CardId: 7, Cost: 3),
        };
        Assert.Equal(1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.Play, 3, CardId: 42, Cost: 2)));
        Assert.Equal(-1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.Play, 3, CardId: 99, Cost: 2)));
        Assert.Equal(-1, ArenaPolicyBot.IndexOf(pool, new Candidate(ActKind.PlayEnhanced, 3, CardId: 42, Cost: 2)));
    }

    [Theory]
    [InlineData("arena_state_sim.json")]
    [InlineData("arena_state_main.json")]
    public void Native_BuildsPositionWhoseMovesMatchArena(string fixture)
    {
        if (!NativeAvailable()) return;
        var s = State(fixture);
        var spec = LiveSpecBuilder.Build(s, Cards);
        var ev = SwbNative.LiveEval(spec);
        Assert.Equal(SwbNative.ObsSize, ev.Obs.Length);
        Assert.NotEmpty(ev.Actions);
        using var doc = JsonDocument.Parse(spec);
        var native = ev.Actions.Select(a => SwbCoreAdapter.ToCandidate(a.Desc, doc.RootElement)).ToList();
        var view = ArenaAdapter.ToView(s, Cards);
        var arena = ArenaAdapter.ToCandidates(s, view, Cards).Select(c => c.Candidate).ToList();
        // AiRENA の手（エクストラPP を除く）は、どれも swb-core 側に対応する手がある
        foreach (var a in arena)
            Assert.True(ArenaPolicyBot.IndexOf(native, a) >= 0, $"swb-core 側に {a} がありません");
    }

    [Fact]
    public void Native_ObservationMatchesSwbCoreForItsOwnLiveView()
    {
        if (!NativeAvailable()) return;
        // swb-core の live_view（fixtures/swbcore_main.json）をそのまま渡すと、局面が作れて合法手が出る
        var msg = JsonNode.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "swbcore_main.json")))!;
        var ev = SwbNative.LiveEval(msg["view"]!.ToJsonString());
        Assert.Equal(msg["options"]!.AsArray().Count, ev.Actions.Count);
    }
}

public class TeacherTests
{
    private static readonly CardDb Cards = CardDb.LoadDefault();

    [Fact]
    public void Teacher_PicksAnArenaMoveFromSimFixture()
    {
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        var s = JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "arena_state_sim.json")), ArenaJson.Options)!;
        using var bot = new ArenaTeacherBot(Cards, worlds: 1, beam: 4);
        var view = ArenaAdapter.ToView(s, Cards);
        var pool = ArenaAdapter.ToCandidates(s, view, Cards);
        int i = bot.ChooseArena(s, view, pool);
        Assert.InRange(i, 0, pool.Count - 1);
        Assert.Equal(1, bot.SearchMoves);
        Assert.Equal(0, bot.FallbackMoves);
    }

    [Theory]
    [InlineData("PlayEnhanced", true)]
    [InlineData("Play", false)]
    public void LiveSpec_MarksAlbertPlayedWithEnhance(string moveKind, bool granted)
    {
        // エンハンスで出したアルベールは、state に印がなくても攻撃時の全体ダメージを持つものとして渡す
        var s = JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "arena_state_sim.json")), ArenaJson.Options)!;
        var me = s.YourSeat == 0 ? s.Battle.First : s.Battle.Second;
        me.Board = [new BoardCard { Card = new CardRef { CardId = 11124110 }, Attack = 3, MaxDefense = 5 }];
        s.ActionHistory = [new ActionHistoryEntry { Seat = s.YourSeat, PlayerTurnCount = me.TurnCount, ActionType = "move", MoveKind = moveKind, Card = new CardRef { CardId = 11124110 } }];
        var unit = LiveSpecBuilder.BuildNode(s, Cards)["me"]!["board"]![0]!.AsObject();
        Assert.Equal(granted, unit.ContainsKey("attack_ability_granted"));
    }

    [Fact]
    public void LiveSpec_CountsFollowersPlayedAfterGabriel()
    {
        // ガブリエルは自分のあとに出したフォロワーの枚数で効果が変わる。前のターンの分も履歴から数えて渡す（スペルと自分自身は数えない）
        var s = JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "arena_state_sim.json")), ArenaJson.Options)!;
        var me = s.YourSeat == 0 ? s.Battle.First : s.Battle.Second;
        me.Board = [new BoardCard { Card = new CardRef { CardId = 11104120 }, Attack = 3, MaxDefense = 3 }];
        s.ActionHistory = new[] { 11122120, 11104120, 11122120, 11123310, 11122110 }.Select(id => new ActionHistoryEntry
            { Seat = s.YourSeat, PlayerTurnCount = me.TurnCount, ActionType = "move", MoveKind = "Play", Card = new CardRef { CardId = id } }).ToList();
        var node = LiveSpecBuilder.BuildNode(s, Cards);
        Assert.Equal(2, (int)node["me"]!["board"]![0]!["listeners"]![0]!["activations"]!);
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        using var env = new SwbNative.Env(node.ToJsonString());
        var back = env.View(0).GetProperty("me").GetProperty("board")[0].GetProperty("listeners")[0];
        Assert.Equal(2, back.GetProperty("activations").GetInt32());
    }

    [Theory]
    [InlineData(5, false, true)]
    [InlineData(6, false, false)]
    [InlineData(5, true, false)]
    public void Teacher_GivesUpOnlyWhenBoardIsLethal(int life, bool guard, bool expected)
    {
        var mine = new List<Unit> { new(0, 10001110, false, 1, 1, 1, guard ? Kw.Guard : Kw.None) };
        var view = new GameView(Phase.Main, 8, true, new Side(life, 5, 8, 0, 0, false, mine, 3, 10),
            new Side(20, 0, 8, 0, 0, false, [new Unit(0, 10001110, false, 5, 5, 5, Kw.None)], 3, 10), []);
        ArenaCandidate[] pool = [new(new Candidate(ActKind.Play), new LegalAction()), new(new Candidate(ActKind.EndTurn), new LegalAction())];
        Assert.Equal(expected, ArenaTeacherBot.GivesUp(view, pool));
        Assert.True(ArenaTeacherBot.GivesUp(view, pool, hopeless: true));
        Assert.False(ArenaTeacherBot.GivesUp(view, pool[1..], hopeless: true));
    }

    [Fact]
    public void Forecast_SummaryMatchesBetweenSpecAndNativeView()
    {
        // 同じ局面なら、AiRENA から組んだものと swb-core から読み戻したもののまとめが一致する（手を打つ前に食い違いを出さない）
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        foreach (var fixture in new[] { "arena_state_sim.json", "arena_state_main.json" })
        {
            var s = JsonSerializer.Deserialize<GameStateResponse>(
                File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", fixture)), ArenaJson.Options)!;
            var node = LiveSpecBuilder.BuildNode(s, Cards);
            using var env = new SwbNative.Env(node.ToJsonString());
            Assert.Equal(Forecast.Summary(node), Forecast.Summary(env.View(0)));
        }
    }

    [Theory]
    [InlineData("arena_state_sim.json")]
    [InlineData("arena_state_main.json")]
    public void Teacher_KeepsSearchingWhenOpponentUsesUnknownCards(string fixture)
    {
        // 相手のカードが全部カード表にない番号（次の弾など）でも、探索で手を選ぶ
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        var s = JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", fixture)), ArenaJson.Options)!;
        int me = s.YourSeat;
        var opp = me == 0 ? s.Battle.Second : s.Battle.First;
        static void New(CardRef c) => c.CardId = 11200000 + c.CardId % 100000;
        foreach (var c in opp.InitialDeck.Concat(opp.DestroyedFollowers).Concat(opp.PublicSpent).Concat(opp.Board.Select(b => b.Card))) New(c);
        foreach (var e in s.ActionHistory ?? []) if (e.Seat != me && e.Card is not null) New(e.Card);
        Assert.All(opp.InitialDeck, c => Assert.Null(Cards.Get(c.CardId)));

        using var bot = new ArenaTeacherBot(Cards, worlds: 2, beam: 4);
        var view = ArenaAdapter.ToView(s, Cards);
        var pool = ArenaAdapter.ToCandidates(s, view, Cards);
        Assert.InRange(bot.ChooseArena(s, view, pool), 0, pool.Count - 1);
        Assert.Equal(1, bot.SearchMoves);
        Assert.Equal(0, bot.FallbackMoves);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    [InlineData(3)]
    public void Teacher_SearchesWorldsInChunks(int worldChunk)
    {
        // 世界を分けて探索しても（8 世界を 2 つずつ・3 つずつ）、分けないときと同じく AiRENA の合法手を選ぶ
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        foreach (var fixture in new[] { "arena_state_sim.json", "arena_state_main.json" })
        {
            var s = JsonSerializer.Deserialize<GameStateResponse>(
                File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", fixture)), ArenaJson.Options)!;
            using var bot = new ArenaTeacherBot(Cards, worlds: 8, beam: 8, worldChunk: worldChunk);
            var view = ArenaAdapter.ToView(s, Cards);
            var pool = ArenaAdapter.ToCandidates(s, view, Cards);
            int i = bot.ChooseArena(s, view, pool);
            Assert.InRange(i, 0, pool.Count - 1);
            Assert.Equal(1, bot.SearchMoves);
            Assert.Equal(0, bot.FallbackMoves);
        }
    }

    [Fact]
    public void Teacher_CompactSearchPicksTheSameMove()
    {
        // 局面を小さく持つ探索（既定）は、局面を丸ごと持つ元の探索（compact=0、世界を分けない）と同じ手を選ぶ
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        foreach (var fixture in new[] { "arena_state_sim.json", "arena_state_main.json" })
        {
            var s = JsonSerializer.Deserialize<GameStateResponse>(
                File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", fixture)), ArenaJson.Options)!;
            var view = ArenaAdapter.ToView(s, Cards);
            var pool = ArenaAdapter.ToCandidates(s, view, Cards);
            foreach (ulong seed in new ulong[] { 1, 2, 3 })
            {
                using var compact = new ArenaTeacherBot(Cards, worlds: 8, beam: 16, seed: seed);
                using var original = new ArenaTeacherBot(Cards, worlds: 8, beam: 16, seed: seed, worldChunk: 0,
                    search: new Dictionary<string, float> { ["compact"] = 0 });
                Assert.Equal(original.ChooseArena(s, view, pool), compact.ChooseArena(s, view, pool));
                Assert.Equal(1, compact.SearchMoves);
                Assert.Equal(0, compact.FallbackMoves);
            }
        }
    }

    private static SwbNative.NativeAction Act(int action, string type) =>
        new(action, JsonDocument.Parse($"{{\"type\":\"{type}\"}}").RootElement.Clone());

    [Fact]
    public void PriorBonus_IsLogProbabilityOverLegalActions()
    {
        var l = new float[SwbNative.ActionSize];
        l[5] = 100; // 合法でない手は無視する
        l[2] = -50; // 下限で止まる
        var b = SwbNative.Teacher.PriorBonus([Act(0, "play"), Act(1, "end_turn"), Act(2, "attack")], () => l, 0.1f);
        Assert.Equal(0.1 * Math.Log(0.5), b[0], 4);
        Assert.Equal(b[0], b[1]);
        Assert.Equal(0.1 * SwbNative.Teacher.PriorFloor, b[2], 4);
        Assert.Equal(0f, b[5]);
        // 効果の選択の途中では使わない
        Assert.Empty(SwbNative.Teacher.PriorBonus([Act(0, "choose"), Act(1, "choose")], () => l, 0.1f));
    }

    [Fact]
    public void Crests_ReachTheEngine()
    {
        try { SwbNative.EnsureLoaded(); }
        catch (DllNotFoundException) { return; }
        var s = JsonSerializer.Deserialize<GameStateResponse>(
            File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "arena_state_sim.json")), ArenaJson.Options)!;
        byte[] Obs() { using var env = new SwbNative.Env(LiveSpecBuilder.Build(s, Cards)); return env.Observe().Obs; }
        var before = Obs();
        var me = s.YourSeat == 0 ? s.Battle.First : s.Battle.Second;
        var opp = s.YourSeat == 0 ? s.Battle.Second : s.Battle.First;
        me.Crests = [new() { Definition = "クレスト：イステンデッドVSマルチルゲート" }, new() { Definition = "クレスト：知らないカード" }];
        opp.Crests = [new() { Definition = "クレスト：万術の咎人・セフィー", UsedThisTurn = true }, new() { Definition = "クレスト：不毛の証言", Countdown = 2 }, new() { Definition = "信仰：旧き天剣・イドメタ", Faith = 3 }];
        opp.HandCount = 5;
        opp.PublicHand = [new() { Card = new() { CardId = 90001210 } }];
        var after = Obs();
        Assert.Equal(5, after[22]); // 相手の手札の枚数は変わらない
        Assert.Equal(0, before[182] | before[183]); // 相手の手札のうち公開された札の1枚目
        Assert.NotEqual(0, after[182] | after[183]);
        // V4 観測の 58・59 バイト目が両者の紋章の数、61 が相手の信仰の数、63 がその値
        Assert.Equal((0, 0), (before[58], before[59]));
        Assert.Equal((1, 2, 1, 3), (after[58], after[59], after[61], after[63]));
    }
}
