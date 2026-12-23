using System.Text.Json;
using System.Text.Json.Nodes;

namespace SwbAi.Arena;

/// <summary>
/// 自分の1手のあとの局面を swb-core の予測と AiRENA の実際とで比べる。新しいカードの効果の読み違いを見つけるための記録用で、
/// 手の選び方は変えない。乱数の効果（ランダムな対象やドロー）では予測が正しくても食い違う。
/// </summary>
public static class Forecast
{
    /// <summary>LiveSpec の形の局面から、両者の体力・手札枚数・PP・場・紋章を1行にまとめる。</summary>
    public static string Summary(JsonElement spec) => $"自分[{Side(spec.GetProperty("me"))}] 相手[{Side(spec.GetProperty("opp"))}]";

    public static string Summary(JsonObject spec)
    {
        using var doc = JsonDocument.Parse(spec.ToJsonString());
        return Summary(doc.RootElement);
    }

    private static string Side(JsonElement s)
    {
        int hand = (s.TryGetProperty("hand", out var h) ? h.GetArrayLength() : 0) + Int(s, "hand_hidden");
        var board = s.GetProperty("board").EnumerateArray().Select(u => u.GetProperty("kind").GetString() == "unit"
            ? $"{Int(u, "card")}:{Int(u, "atk")}/{Int(u, "hp")}"
            : $"{Int(u, "card")}:{Int(u, "countdown")}");
        IEnumerable<string> crests = s.TryGetProperty("emblems", out var e) ? e.EnumerateArray().Select(x => $"{x.GetProperty("id").GetString()}:{Int(x, "countdown")}").Order() : [];
        return $"体力{Int(s, "hp")} PP{Int(s, "pp")} 手札{hand} 場 {string.Join(" ", board)} 紋章 {string.Join(" ", crests)}";
    }

    private static int Int(JsonElement o, string name) =>
        o.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Number ? v.GetInt32() : 0;
}
