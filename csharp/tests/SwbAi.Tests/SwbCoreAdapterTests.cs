using System.Text.Json;
using SwbAi.Cli;
using SwbAi.Core;
using Xunit;

namespace SwbAi.Tests;

/// <summary>selfplay/harness.py が送る実際のメッセージ（swb-core 2.1.0-rc.3 から採取）で変換を確かめる。</summary>
public class SwbCoreAdapterTests
{
    private static JsonElement Load(string name) =>
        JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", name))).RootElement;

    private static (GameView View, List<Candidate> Cands) Parse(JsonElement msg)
    {
        var view = msg.GetProperty("view");
        var cands = msg.GetProperty("options").EnumerateArray().Select(o => SwbCoreAdapter.ToCandidate(o, view)).ToList();
        return (SwbCoreAdapter.ToView(view, msg.GetProperty("seat").GetInt32(), cands), cands);
    }

    [Fact]
    public void MainPhaseMapsPlaysAndAttacks()
    {
        var (v, c) = Parse(Load("swbcore_main.json"));
        Assert.Equal(Phase.Main, v.Phase);
        Assert.Contains(c, x => x.Kind == ActKind.EndTurn);
        Assert.Contains(c, x => x.Kind == ActKind.Play && x.Cost > 0 && x.Source is not null);
        var atk = c.First(x => x.Kind == ActKind.AttackFollower);
        Assert.NotNull(v.MyUnit(atk.Source));
        Assert.NotNull(v.OppUnit(atk.Target));
        Assert.Equal(v.Hand.Count, v.Me.HandCount);
    }

    [Fact]
    public void MulliganOptionsBecomeReplaceSets()
    {
        var (v, c) = Parse(Load("swbcore_mulligan.json"));
        Assert.Equal(Phase.Mulligan, v.Phase);
        Assert.All(c, x => Assert.Equal(ActKind.Mulligan, x.Kind));
        Assert.Empty(c[0].Replace!);                         // option_index 0 = 全キープ
        Assert.Equal(Enumerable.Range(0, v.Hand.Count), c[^1].Replace!); // 最後 = 全交換
    }

    [Fact]
    public void BoardChoiceHasTarget()
    {
        var (v, c) = Parse(Load("swbcore_choose_board.json"));
        Assert.Equal(Phase.Choice, v.Phase);
        Assert.All(c, x => Assert.Equal(ChoiceZone.Board, x.Choice!.Zone));
    }

    [Fact]
    public void StdioBotAnswersEachDecide()
    {
        var lines = new[] { "swbcore_mulligan.json", "swbcore_main.json", "swbcore_choose_board.json" }
            .Select(f => Load(f).GetRawText().Replace("\n", "").Replace("\r", ""))
            .Append("{\"type\":\"shutdown\"}");
        var output = new StringWriter();
        StdioBot.Run(new RuleBot(CardDb.LoadDefault()), new StringReader(string.Join("\n", lines)), output);
        var replies = output.ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(3, replies.Length);
        Assert.All(replies, r => Assert.True(JsonDocument.Parse(r).RootElement.GetProperty("index").GetInt32() >= 0));
    }
}
