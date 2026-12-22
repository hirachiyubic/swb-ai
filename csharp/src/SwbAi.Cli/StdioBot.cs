using System.Text.Json;
using System.Text.Json.Nodes;
using SwbAi.Arena;
using SwbAi.Core;

namespace SwbAi.Cli;

/// <summary>
/// selfplay/harness.py と話す JSON Lines の Bot。1行1メッセージ。
///   harness → bot: {"type":"start","seat":0} / {"type":"decide","seat":0,"view":{live_view},"options":[{describe_action},...]}
///                  / {"type":"end","winner":0|1|null} / {"type":"shutdown"}
///                  / {"type":"decide_arena","state":{SV AiRENA の GameStateResponse}}
///   bot → harness: decide には {"index": k}、decide_arena には {"index": legalActions の添字, "return_indices": [...]} を返す。
/// decide_arena は SV AiRENA 接続と同じ変換（ArenaAdapter・LiveSpecBuilder）を通す検証用（selfplay/arena_sim.py）。
/// </summary>
public static class StdioBot
{
    public static void Run(IBot bot, TextReader input, TextWriter output, TextWriter? debug = null, CardDb? cards = null)
    {
        string? line;
        while ((line = input.ReadLine()) != null)
        {
            if (line.Length == 0) continue;
            using var doc = JsonDocument.Parse(line);
            var msg = doc.RootElement;
            switch (msg.GetProperty("type").GetString())
            {
                case "decide":
                    int index = Decide(bot, msg, debug);
                    output.WriteLine(new JsonObject { ["index"] = index }.ToJsonString());
                    output.Flush();
                    break;
                case "decide_arena":
                    output.WriteLine(DecideArena(bot, msg, cards ?? CardDb.Empty, debug).ToJsonString());
                    output.Flush();
                    break;
                case "build_spec":
                {
                    // 検証用: AiRENA 形式の state から組み立てた LiveSpec をそのまま返す
                    var st = msg.GetProperty("state").Deserialize<GameStateResponse>(ArenaJson.Options)!;
                    output.WriteLine(LiveSpecBuilder.Build(st, cards ?? CardDb.Empty));
                    output.Flush();
                    break;
                }
                case "shutdown":
                    if (bot is SwbAi.Policy.ArenaPolicyBot pb)
                        Console.Error.WriteLine($"方策で選んだ手 {pb.PolicyMoves} / RuleBot に任せた手 {pb.FallbackMoves} / 履歴なしで組み立てた局面 {pb.ReducedSpecMoves}");
                    if (bot is SwbAi.Policy.ArenaTeacherBot tb)
                        Console.Error.WriteLine($"探索で選んだ手 {tb.SearchMoves} / RuleBot に任せた手 {tb.FallbackMoves}");
                    return;
            }
        }
    }

    public static int Decide(IBot bot, JsonElement msg, TextWriter? debug = null)
    {
        int seat = msg.GetProperty("seat").GetInt32();
        var view = msg.GetProperty("view");
        var cands = msg.GetProperty("options").EnumerateArray().Select(o => SwbCoreAdapter.ToCandidate(o, view)).ToList();
        var gv = SwbCoreAdapter.ToView(view, seat, cands);
        int i = Math.Clamp(bot.Choose(gv, cands), 0, cands.Count - 1);
        debug?.WriteLine($"turn={gv.Turn} pick={cands[i]}");
        return i;
    }

    public static JsonObject DecideArena(IBot bot, JsonElement msg, CardDb cards, TextWriter? debug = null)
    {
        var state = msg.GetProperty("state").Deserialize<GameStateResponse>(ArenaJson.Options)!;
        var view = ArenaAdapter.ToView(state, cards);
        var pool = ArenaAdapter.ToCandidates(state, view, cards);
        int k = bot is IArenaBot ab ? ab.ChooseArena(state, view, pool) : bot.Choose(view, pool.Select(p => p.Candidate).ToList());
        var pick = pool[Math.Clamp(k, 0, pool.Count - 1)];
        debug?.WriteLine($"turn={view.Turn} pick={pick.Candidate}");
        var res = new JsonObject { ["index"] = state.LegalActions.IndexOf(pick.Source) };
        if (pick.ReturnIndices is { } r) res["return_indices"] = new JsonArray([.. r.Select(x => (JsonNode?)JsonValue.Create(x))]);
        if (bot is IArenaBot { PlannedChoices: { Count: > 0 } pc }) res["choices"] = new JsonArray([.. pc.Select(x => (JsonNode?)JsonValue.Create(x))]);
        return res;
    }
}
