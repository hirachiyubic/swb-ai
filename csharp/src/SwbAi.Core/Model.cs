namespace SwbAi.Core;

/// <summary>キーワード。ビット配置は SV AiRENA の keywords と同じ。</summary>
[Flags]
public enum Kw
{
    None = 0,
    Guard = 1,
    Storm = 2,
    Rush = 4,
    Bane = 8,
    Drain = 16,
    Barrier = 32,
    Intimidate = 256,
    Ambush = 512,
    CantAttack = 8192,
}

public enum Phase { Mulligan, Main, Choice, Finished }

/// <summary>場のカード1枚（フォロワーかアミュレット）。</summary>
public sealed record Unit(
    int Slot,
    int CardId,
    bool IsAmulet,
    int Attack,
    int Hp,
    int MaxHp,
    Kw Keywords,
    bool Evolved = false,
    bool SuperEvolved = false,
    int? Countdown = null)
{
    public bool Has(Kw k) => (Keywords & k) != 0;

    /// <summary>除去・交換の優先度に使う脅威度。</summary>
    public int Threat => IsAmulet ? (Countdown is null ? 1 : 3) : Attack * 2 + Hp + (Has(Kw.Guard) ? 2 : 0) + (Has(Kw.Storm) ? 1 : 0);
}

public sealed record HandCard(int Slot, int CardId, int Cost);

public sealed record Side(
    int Life,
    int Pp,
    int MaxPp,
    int Ep,
    int Sep,
    bool EvolvedThisTurn,
    IReadOnlyList<Unit> Board,
    int HandCount,
    int DeckCount)
{
    public bool HasGuard => Board.Any(u => !u.IsAmulet && u.Has(Kw.Guard));
}

/// <summary>Bot が見る局面。SV AiRENA と swb-core の両方からこの形に変換する。</summary>
public sealed record GameView(
    Phase Phase,
    int Turn,
    bool IsFirst,
    Side Me,
    Side Opp,
    IReadOnlyList<HandCard> Hand)
{
    public Unit? MyUnit(int? slot) => slot is int s ? Me.Board.FirstOrDefault(u => u.Slot == s) : null;
    public Unit? OppUnit(int? slot) => slot is int s ? Opp.Board.FirstOrDefault(u => u.Slot == s) : null;
    public HandCard? HandAt(int? slot) => slot is int s ? Hand.FirstOrDefault(h => h.Slot == s) : null;
}

public enum ActKind
{
    Mulligan,
    Play,
    PlayEnhanced,
    PlayAccelerate,
    PlayCrystallize,
    Fuse,
    Act,
    Evolve,
    SuperEvolve,
    AttackFollower,
    AttackLeader,
    ExtraPp,
    EndTurn,
    Choose,
}

public enum ChoiceZone { Unknown, Board, Hand, Graveyard, Leader, Mode, Fusion, Confirm }

/// <summary>選択肢の対象。SV AiRENA の choices は番号だけなので Zone=Unknown になる。</summary>
public sealed record ChoiceTarget(ChoiceZone Zone, bool? Mine, int? Slot, int? CardId, string? Label = null);

/// <summary>合法手1つ。Source は手札位置（プレイ系）か自分の場の位置（攻撃・進化・起動）。</summary>
public sealed record Candidate(
    ActKind Kind,
    int? Source = null,
    int? Target = null,
    int CardId = 0,
    int Cost = 0,
    IReadOnlyList<int>? Replace = null,
    ChoiceTarget? Choice = null,
    string Label = "")
{
    public override string ToString() => Label.Length > 0 ? $"{Kind}:{Label}" : $"{Kind}(src={Source},tgt={Target},card={CardId})";
}

public interface IBot
{
    string Name { get; }

    /// <summary>candidates の中から1つ選んで添字を返す。</summary>
    int Choose(GameView view, IReadOnlyList<Candidate> candidates);
}
