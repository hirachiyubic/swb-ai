using System.Text.Json;

namespace SwbAi.Core;

public enum CardType { Follower = 0, Spell = 1, Amulet = 2 }

public sealed record CardInfo(int Id, int Cost, CardType Type, int Attack, int Life, int ClassId, Kw Keywords);

/// <summary>data/cards.json（selfplay/make_cards.py で swb-core から生成）を読むカード表。</summary>
public sealed class CardDb
{
    private readonly Dictionary<int, CardInfo> _cards;

    public CardDb(Dictionary<int, CardInfo> cards) => _cards = cards;

    public int Count => _cards.Count;

    public CardInfo? Get(int id) => _cards.TryGetValue(id, out var c) ? c : null;

    public static CardDb Empty { get; } = new(new Dictionary<int, CardInfo>());

    public static CardDb Load(string path)
    {
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var cards = new Dictionary<int, CardInfo>();
        foreach (var p in doc.RootElement.GetProperty("cards").EnumerateObject())
        {
            var a = p.Value;
            int id = int.Parse(p.Name);
            cards[id] = new CardInfo(id, a[0].GetInt32(), (CardType)a[1].GetInt32(), a[2].GetInt32(), a[3].GetInt32(), a[4].GetInt32(), (Kw)a[5].GetInt32());
        }
        return new CardDb(cards);
    }

    public static CardDb LoadDefault() =>
        DataFiles.Find("cards.json") is string f ? Load(f) : Empty;
}
