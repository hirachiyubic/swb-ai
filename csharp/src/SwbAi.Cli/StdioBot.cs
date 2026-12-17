using System.Text.Json;
using System.Text.Json.Nodes;
using SwbAi.Core;

namespace SwbAi.Cli;

/// <summary>
/// selfplay/harness.py と話す JSON Lines の Bot。1行1メッセージ。
///   harness → bot: {"type":"start","seat":0} / {"type":"decide","seat":0,"view":{live_view},"options":[{describe_action},...]}
///                  / {"type":"end","winner":0|1|null} / {"type":"shutdown"}
///   bot → harness: decide にだけ {"index": k} を返す。
/// </summary>
public static class StdioBot
{
    public static void Run(IBot bot, TextReader input, TextWriter output, TextWriter? debug = null)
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
                case "shutdown":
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
}
