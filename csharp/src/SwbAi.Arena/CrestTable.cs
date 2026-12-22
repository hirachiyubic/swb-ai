using System.Text.Json;
using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>
/// AiRENA のクレスト（紋章）の表示名 → swb-core の紋章・信仰の対応表（data/crests.json、stage8/crest.py で公開対局から生成）。
/// AiRENA は「クレスト：イステンデッドVSマルチルゲート」「信仰：旧き天剣・イドメタ」のように、元のカード名で返す。
/// </summary>
public static class CrestTable
{
    /// <summary>Once は、1ターンに1回だけ働く効果の番号（使用済みの印を付けるのに使う）。</summary>
    public sealed record Entry(string Id, bool IsFaith, IReadOnlyList<int> Once);

    private static readonly Lazy<IReadOnlyDictionary<string, Entry>> Table = new(Load);

    public static Entry? Find(string definition)
    {
        string name = definition;
        foreach (var prefix in new[] { "クレスト：", "信仰：" })
            if (name.StartsWith(prefix, StringComparison.Ordinal)) name = name[prefix.Length..];
        return Table.Value.GetValueOrDefault(name);
    }

    private static IReadOnlyDictionary<string, Entry> Load()
    {
        var d = new Dictionary<string, Entry>();
        if (DataFiles.Find("crests.json") is not string f) return d;
        using var doc = JsonDocument.Parse(File.ReadAllText(f));
        foreach (var p in doc.RootElement.EnumerateObject())
        {
            var once = p.Value.TryGetProperty("once", out var o) ? o.EnumerateArray().Select(x => x.GetInt32()).ToArray() : [];
            d[p.Name] = new Entry(p.Value.GetProperty("id").GetString()!, p.Value.GetProperty("kind").GetString() == "faith", once);
        }
        return d;
    }
}
