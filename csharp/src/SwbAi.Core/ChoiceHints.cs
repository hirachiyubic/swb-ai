using System.Text.Json;

namespace SwbAi.Core;

public enum ChoiceKind { OwnHand, OppBoard, OwnBoard }

/// <summary>
/// 「どのカードのどの行動で、最初の選択が何を指すか」の表（data/choice_hints.json、selfplay/make_choice_hints.py で生成）。
/// SV AiRENA は選択候補を番号でしか返さないので、これで候補を自前で組み立てる。
/// キーは "play:10574120" のような "<行動>:<cardId>"。
/// </summary>
public sealed class ChoiceHints(Dictionary<string, ChoiceKind> hints)
{
    public static ChoiceHints Empty { get; } = new([]);

    public int Count => hints.Count;

    public ChoiceKind? Get(string action, int cardId) => hints.TryGetValue($"{action}:{cardId}", out var k) ? k : null;

    public static ChoiceHints Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var d = new Dictionary<string, ChoiceKind>();
        foreach (var p in doc.RootElement.GetProperty("hints").EnumerateObject())
        {
            d[p.Name] = p.Value.GetString() switch
            {
                "own_hand" => ChoiceKind.OwnHand,
                "opp_board" => ChoiceKind.OppBoard,
                "own_board" => ChoiceKind.OwnBoard,
                var other => throw new InvalidDataException($"unknown choice kind {other}"),
            };
        }
        return new ChoiceHints(d);
    }

    public static ChoiceHints LoadDefault() =>
        DataFiles.Find("choice_hints.json") is string f ? Load(f) : Empty;
}

public static class DataFiles
{
    /// <summary>実行ファイルの隣の data/、なければカレントから親へたどった data/ にあるファイルを探す。</summary>
    public static string? Find(string name)
    {
        var candidates = new List<string> { Path.Combine(AppContext.BaseDirectory, "data", name) };
        for (var dir = new DirectoryInfo(Directory.GetCurrentDirectory()); dir != null; dir = dir.Parent)
            candidates.Add(Path.Combine(dir.FullName, "data", name));
        return candidates.FirstOrDefault(File.Exists);
    }
}
