using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using SwbAi.Arena;
using SwbAi.Core;
using Xunit;

namespace SwbAi.Tests;

public class ArenaTests
{
    private static readonly CardDb Cards = CardDb.LoadDefault();

    private static string Fixture(string name) => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", name));

    private static GameStateResponse State(string name) =>
        JsonSerializer.Deserialize<GameStateResponse>(Fixture(name), ArenaJson.Options)!;

    [Fact]
    public void ParsesStateWithStringNumbers()
    {
        var s = State("arena_state_main.json");
        Assert.Equal(23, s.Seq);
        Assert.Equal(1, s.YourSeat);
        Assert.Equal(5, s.Battle.First.Life);
        Assert.Equal(28, s.Battle.Second.DeckCount);
        Assert.Equal(3, s.Battle.Second.Board[0].Attack);
        Assert.Equal(8, s.LegalActions.Count);
    }

    [Fact]
    public void ViewUsesOwnSeatAndCardCosts()
    {
        var s = State("arena_state_main.json");
        var v = ArenaAdapter.ToView(s, Cards);
        Assert.False(v.IsFirst);
        Assert.Equal(15, v.Me.Life);
        Assert.Equal(5, v.Opp.Life);
        Assert.Equal(new[] { 9, 2, Cards.Get(11071110)!.Cost - 1 }, v.Hand.Select(h => h.Cost));
        Assert.Equal(4, v.Opp.HandCount);
    }

    /// <summary>3回攻撃のベルテゾールが1回攻撃したあと、残り2回をエンジンに渡す。渡さずに勝ちを逃した対局があった。</summary>
    [Fact]
    public void MultiAttackFollowerKeepsRemainingAttacks()
    {
        var s = State("arena_state_main.json");
        var unit = s.Battle.Second.Board[0];
        s.LegalActions.Clear();
        unit.AttacksThisTurn = 1;
        System.Text.Json.Nodes.JsonNode Unit() => LiveSpecBuilder.BuildNode(s, Cards)["me"]!["board"]![0]!;
        Assert.True((bool)Unit()["attacked"]!);
        unit.Card.CardId = 10924120;
        Assert.False((bool)Unit()["attacked"]!);
        Assert.Equal(2, (int)Unit()["attacks_remaining"]!);
        unit.AttacksThisTurn = 3;
        Assert.True((bool)Unit()["attacked"]!);
    }

    /// <summary>このターンのアクトだけをエンジンに渡す（前のターンのものと相手のものは数えない）。</summary>
    [Fact]
    public void AmuletsActivatedThisTurnComeFromHistory()
    {
        var s = State("arena_state_main.json");
        int turn = s.Battle.Second.TurnCount;
        ActionHistoryEntry Act(int seat, int t) => new() { Seat = seat, PlayerTurnCount = t, ActionType = "move", MoveKind = "Act", Card = new CardRef { CardId = 90001210 } };
        s.ActionHistory = [Act(1, turn - 1), Act(0, turn), Act(1, turn)];
        var me = LiveSpecBuilder.BuildNode(s, Cards)["me"]!;
        Assert.Equal(new[] { 90001210 }, me["amulets_activated_this_turn"]!.AsArray().Select(x => (int)x!));
    }

    [Fact]
    public void CandidatesSkipExtraPpAndRuleBotFindsLethal()
    {
        var s = State("arena_state_main.json");
        var v = ArenaAdapter.ToView(s, Cards);
        var c = ArenaAdapter.ToCandidates(s, v, Cards);
        Assert.Equal(7, c.Count);
        Assert.DoesNotContain(c, x => x.Source.MoveKind == "ExtraPp");
        var pick = c[new RuleBot(Cards).Choose(v, c.Select(x => x.Candidate).ToList())];
        Assert.Equal("AttackLeader", pick.Source.MoveKind);
        Assert.Equal(0, pick.Source.Index);
        var req = ArenaAdapter.ToRequest(pick, s.Seq);
        Assert.Equal(23, req.ExpectedSeq);
        Assert.Equal("move", req.ActionType);
    }

    [Fact]
    public void SingleMulliganEntryExpandsToSubsets()
    {
        var s = State("arena_state_mulligan.json");
        var v = ArenaAdapter.ToView(s, Cards);
        var c = ArenaAdapter.ToCandidates(s, v, Cards);
        Assert.Equal(16, c.Count);
        var pick = c[new RuleBot(Cards).Choose(v, c.Select(x => x.Candidate).ToList())];
        var req = ArenaAdapter.ToRequest(pick, s.Seq);
        // 手札コスト 2・9・1・7 → 9 と 7 を返す
        Assert.Equal(new[] { 1, 3 }, req.ReturnIndices!);
        Assert.Null(req.MoveKind);
    }

    [Fact]
    public void ChoiceAttemptsGrowWhenMoreChoicesAreNeeded()
    {
        var multi = new LegalAction { ActionType = "move", Choices = [0, 1, 2] };
        Assert.Equal(new[] { "1", "1,0", "1,0,0", "1,0,0,0" }, ArenaAdapter.ChoiceAttempts(multi, 1).Select(Show));
        var single = new LegalAction { ActionType = "move", Choices = [0] };
        Assert.Equal(new[] { "null", "0", "0,0", "0,0,0", "0,0,0,0" }, ArenaAdapter.ChoiceAttempts(single, 0).Select(Show));
        var none = new LegalAction { ActionType = "move", Choices = null };
        Assert.Equal(new[] { "null", "0", "0,0", "0,0,0" }, ArenaAdapter.ChoiceAttempts(none, 0).Select(Show));
        static string Show(List<int>? l) => l is null ? "null" : string.Join(",", l);
    }

    // ---------- ArenaRunner を偽サーバーで通す ----------

    private sealed class FakeArena : HttpMessageHandler
    {
        public readonly List<(string Method, string Path, string? Body, string? Key, string? Index)> Calls = [];
        public Func<HttpRequestMessage, string?, (HttpStatusCode, string)> Handle = (_, _) => (HttpStatusCode.NotFound, "{}");

        protected override async Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken ct)
        {
            string? body = request.Content is null ? null : await request.Content.ReadAsStringAsync(ct);
            Calls.Add((request.Method.Method, request.RequestUri!.PathAndQuery, body,
                request.Headers.TryGetValues("X-Api-Key", out var k) ? k.First() : null,
                request.Headers.TryGetValues("X-Agent-Index", out var i) ? i.First() : null));
            var (code, json) = Handle(request, body);
            return new HttpResponseMessage(code) { Content = new StringContent(json, Encoding.UTF8, "application/json") };
        }
    }

    private static string Finished(string stateJson, int winner)
    {
        var n = JsonNode.Parse(stateJson)!;
        n["status"] = "finished";
        n["phase"] = "finished";
        n["isYourTurn"] = false;
        n["seq"] = 24;
        n["legalActions"] = new JsonArray();
        n["battle"]!["winner"] = winner;
        return n.ToJsonString();
    }

    private static ArenaRunner Runner(FakeArena fake, int? agentIndex = null, string? room = null) =>
        new(new ArenaClient(new HttpClient(fake) { BaseAddress = new Uri("https://arena.test") }, "sva_key_test", agentIndex) { Delay = (_, _) => Task.CompletedTask },
            new RuleBot(Cards), Cards, new ArenaRunnerOptions { RoomKey = room })
        { Delay = (_, _) => Task.CompletedTask };

    [Fact]
    public async Task MatchesPlaysAndWins()
    {
        string main = Fixture("arena_state_main.json");
        var fake = new FakeArena();
        int polls = 0;
        fake.Handle = (req, body) => req.RequestUri!.AbsolutePath switch
        {
            "/api/join-game" => (HttpStatusCode.OK, """{"status":"waiting","gameId":null,"seat":null,"opponentName":null,"opponentRating":null,"pollPath":"/matchmaking/11111111-2222-3333-4444-555555555555"}"""),
            "/api/matchmaking/11111111-2222-3333-4444-555555555555" => ++polls < 2
                ? (HttpStatusCode.OK, """{"status":"waiting","gameId":null,"seat":null,"opponentName":null,"opponentRating":null,"pollPath":"/matchmaking/11111111-2222-3333-4444-555555555555"}""")
                : (HttpStatusCode.OK, """{"status":"matched","gameId":"7f9c1b8e-0000-4000-8000-000000000001","seat":"1","opponentName":"opp","opponentRating":"1600","isRated":false}"""),
            "/api/games/7f9c1b8e-0000-4000-8000-000000000001/state" => (HttpStatusCode.OK, main),
            "/api/games/7f9c1b8e-0000-4000-8000-000000000001/action" => (HttpStatusCode.OK, Finished(main, 1)),
            _ => (HttpStatusCode.NotFound, """{"error":"not_found","message":"?"}"""),
        };
        var results = await Runner(fake, agentIndex: 2, room: "swbai-test").RunAsync(1);

        Assert.Single(results);
        Assert.Equal("win", results[0].Outcome);
        Assert.Equal("POST /api/join-game?key=swbai-test", $"{fake.Calls[0].Method} {fake.Calls[0].Path}");
        Assert.Equal("{}", fake.Calls[0].Body);
        Assert.All(fake.Calls, c => Assert.Equal("sva_key_test", c.Key));
        Assert.All(fake.Calls, c => Assert.Equal("2", c.Index));
        var action = fake.Calls.Single(c => c.Path.EndsWith("/action"));
        var sent = JsonNode.Parse(action.Body!)!;
        Assert.Equal(23, (int)sent["expectedSeq"]!);
        Assert.Equal("AttackLeader", (string)sent["moveKind"]!);
        Assert.Null(sent["choices"]);
    }

    [Fact]
    public async Task WaitingWithoutPollPathRejoins()
    {
        // ルームマッチでは pollPath なしの waiting が返った（2026-12-17 実機）。join-game を送り直して待つ
        var fake = new FakeArena();
        int joins = 0;
        fake.Handle = (req, _) => req.RequestUri!.AbsolutePath == "/api/join-game"
            ? (++joins < 3
                ? (HttpStatusCode.OK, """{"status":"waiting","gameId":null,"seat":null,"opponentName":null,"opponentRating":null}""")
                : (HttpStatusCode.OK, """{"status":"matched","gameId":"g1","seat":0,"opponentName":"x","opponentRating":1500,"isRated":false}"""))
            : (HttpStatusCode.NotFound, """{"error":"not_found","message":"?"}""");
        var (gameId, _) = await Runner(fake, room: "r1").MatchAsync();
        Assert.Equal("g1", gameId);
        Assert.Equal(3, joins);
        Assert.All(fake.Calls, c => Assert.Equal("/api/join-game?key=r1", c.Path));
    }

    [Fact]
    public async Task RetriesWithMoreChoicesOnInvalidChoices()
    {
        // リーサルのない局面にして、choices 付きの「人滅の執事をプレイ」だけを残す
        var n = JsonNode.Parse(Fixture("arena_state_main.json"))!;
        n["battle"]!["first"]!["life"] = 20;
        var only = n["legalActions"]![1]!.DeepClone();
        n["legalActions"] = new JsonArray(only, JsonNode.Parse("""{"actionType":"end_turn","moveKind":null,"index":null,"cardId":null,"cardName":null,"target":null,"targetCardId":null,"targetCardName":null,"choices":null,"label":"end"}"""));
        string state = n.ToJsonString();

        var fake = new FakeArena();
        var sentChoices = new List<string>();
        fake.Handle = (req, body) =>
        {
            if (req.RequestUri!.AbsolutePath.EndsWith("/state")) return (HttpStatusCode.OK, state);
            var choices = JsonNode.Parse(body!)!["choices"];
            sentChoices.Add(choices?.ToJsonString() ?? "null");
            return choices is JsonArray { Count: 2 }
                ? (HttpStatusCode.OK, Finished(state, 0))
                : (HttpStatusCode.BadRequest, """{"error":"invalid_choices","message":"選択が不足しています"}""");
        };
        var r = await Runner(fake).PlayGameAsync("7f9c1b8e-0000-4000-8000-000000000001");
        Assert.Equal("loss", r.Outcome);
        Assert.Equal(new[] { "[0]", "[0,0]" }, sentChoices);
    }

    [Fact]
    public async Task RefetchesStateOnSeqConflict()
    {
        string main = Fixture("arena_state_main.json");
        var fake = new FakeArena();
        int actions = 0;
        fake.Handle = (req, body) =>
        {
            if (req.RequestUri!.AbsolutePath.EndsWith("/state")) return (HttpStatusCode.OK, actions == 0 ? main : Finished(main, 1));
            actions++;
            return (HttpStatusCode.Conflict, """{"error":"seq_mismatch","message":"seq が一致しません"}""");
        };
        var r = await Runner(fake).PlayGameAsync("7f9c1b8e-0000-4000-8000-000000000001");
        Assert.Equal("win", r.Outcome);
        Assert.Equal(1, actions);
    }

    [Fact]
    public async Task IllegalMoveIsDroppedAndAnotherIsTried()
    {
        string main = Fixture("arena_state_main.json");
        var fake = new FakeArena();
        var kinds = new List<string>();
        fake.Handle = (req, body) =>
        {
            if (req.RequestUri!.AbsolutePath.EndsWith("/state")) return (HttpStatusCode.OK, main);
            var k = (string?)JsonNode.Parse(body!)!["moveKind"] ?? "end_turn";
            kinds.Add(k);
            return kinds.Count == 1
                ? (HttpStatusCode.BadRequest, """{"error":"illegal_move","message":"合法手ではありません"}""")
                : (HttpStatusCode.OK, Finished(main, 1));
        };
        var r = await Runner(fake).PlayGameAsync("7f9c1b8e-0000-4000-8000-000000000001");
        Assert.Equal("win", r.Outcome);
        Assert.Equal(2, kinds.Count);
        Assert.Equal("AttackLeader", kinds[0]);
    }

    [Fact]
    public async Task ApiErrorsCarryCodeAndTransientErrorsRetry()
    {
        var fake = new FakeArena();
        int n = 0;
        fake.Handle = (_, _) => ++n < 3 ? (HttpStatusCode.ServiceUnavailable, "busy") : (HttpStatusCode.Unauthorized, """{"error":"unauthorized","message":"API キーが無効です"}""");
        var client = new ArenaClient(new HttpClient(fake) { BaseAddress = new Uri("https://arena.test") }, "bad") { Delay = (_, _) => Task.CompletedTask };
        var e = await Assert.ThrowsAsync<ArenaApiException>(() => client.ListAgentsAsync());
        Assert.Equal("unauthorized", e.Error);
        Assert.Equal(3, n);
        Assert.Null(fake.Calls[0].Index);
    }
}
