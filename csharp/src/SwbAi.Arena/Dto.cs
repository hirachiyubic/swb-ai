using System.Text.Json;
using System.Text.Json.Serialization;

namespace SwbAi.Arena;

// SV AiRENA API 1.0.0（OpenAPI 3.1.0、2026-12-17 取得）の必要な部分だけ。
// 数値は文字列で来ることもある（type: [string, integer]）ので AllowReadingFromString で読む。

public static class ArenaJson
{
    public static readonly JsonSerializerOptions Options = new(JsonSerializerDefaults.Web)
    {
        NumberHandling = JsonNumberHandling.AllowReadingFromString,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };
}

public sealed class ApiError
{
    public string Error { get; set; } = "";
    public string Message { get; set; } = "";
}

public sealed class JoinGameResponse
{
    public string Status { get; set; } = "";
    public string? GameId { get; set; }
    public int? Seat { get; set; }
    public string? OpponentName { get; set; }
    public int? OpponentRating { get; set; }
    public string? PollPath { get; set; }
    public bool? IsRated { get; set; }
}

public sealed class GameStateResponse
{
    public string GameId { get; set; } = "";
    public string Status { get; set; } = "";
    public string Phase { get; set; } = "";
    public int Seq { get; set; }
    public int YourSeat { get; set; }
    public bool IsYourTurn { get; set; }
    public BattleState Battle { get; set; } = new();
    public List<LegalAction> LegalActions { get; set; } = [];
    public int? RulesVersion { get; set; }
    public List<ActionHistoryEntry>? ActionHistory { get; set; }
}

/// <summary>公開行動履歴の1件（2026-12-14 追加）。</summary>
public sealed class ActionHistoryEntry
{
    public int Seq { get; set; }
    public int TotalTurns { get; set; }
    public int PlayerTurnCount { get; set; }
    public int Seat { get; set; }
    public string ActionType { get; set; } = "";
    public string? MoveKind { get; set; }
    public CardRef? Card { get; set; }
    public CardRef? TargetCard { get; set; }
    /// <summary>融合に使った素材の枚数（素材が何かは公開されない）。</summary>
    public int? FuseCount { get; set; }
    public string? Description { get; set; }
}

public sealed class BattleState
{
    public PlayerState First { get; set; } = new();
    public PlayerState Second { get; set; } = new();
    public int Current { get; set; }
    public int TotalTurns { get; set; }
    public int TurnLimit { get; set; }
    public int? Winner { get; set; }
    public bool IsBothLose { get; set; }
}

public sealed class CardRef
{
    public int CardId { get; set; }
    public string Form { get; set; } = "base";
}

public sealed class PlayerState
{
    public bool IsSecond { get; set; }
    public int Life { get; set; }
    public int MaxLife { get; set; }
    public int MaxPp { get; set; }
    public int Pp { get; set; }
    public int TurnCount { get; set; }
    public int Ep { get; set; }
    public int Sep { get; set; }
    public bool EvolvedThisTurn { get; set; }
    public bool ExtraPpEarlyUsed { get; set; }
    public bool ExtraPpLateUsed { get; set; }
    public bool ExtraPpUsedThisTurn { get; set; }
    public bool ExtraPpSpentThisTurn { get; set; }
    public bool AttackedLeaderThisTurn { get; set; }
    public bool AttackedLeaderPrevTurn { get; set; }
    public int Combo { get; set; }
    public int Rally { get; set; }
    public int HandCount { get; set; }
    public int DeckCount { get; set; }
    public int GraveyardCount { get; set; }
    public int BanishedCount { get; set; }
    public int DestroyedCountAtTurnStart { get; set; }
    public List<CardRef> InitialDeck { get; set; } = [];
    public List<CardRef> DestroyedFollowers { get; set; } = [];
    public List<CardRef> PublicSpent { get; set; } = [];
    public List<BoardCard> Board { get; set; } = [];
    public List<CrestDto> Crests { get; set; } = [];
    public List<HandCardDto>? Hand { get; set; }
    public List<DeckEntryDto>? Deck { get; set; }
    public List<PublicHandCardDto>? PublicHand { get; set; }
}

public sealed class CrestDto
{
    public string Definition { get; set; } = "";
    public int? Countdown { get; set; }
    public int Stage { get; set; }
    public int Faith { get; set; }
    public bool UsedThisTurn { get; set; }
}

public sealed class DeckEntryDto
{
    public CardRef Card { get; set; } = new();
    public int AtkOffset { get; set; }
    public int DefOffset { get; set; }
    public int CostMod { get; set; }
    public int Boosts { get; set; }
}

public sealed class PublicHandCardDto
{
    public CardRef Card { get; set; } = new();
    public int AtkMod { get; set; }
    public int CostDiscount { get; set; }
}

/// <summary>follower と amulet を1つのクラスで受ける（type で区別）。</summary>
public sealed class BoardCard
{
    public string Type { get; set; } = "follower";
    public CardRef Card { get; set; } = new();
    public int Attack { get; set; }
    public int MaxDefense { get; set; }
    public int Damage { get; set; }
    public bool IsEvolved { get; set; }
    public bool IsSuperEvolved { get; set; }
    public bool PlayedThisTurn { get; set; }
    public int AttacksThisTurn { get; set; }
    public int TempAtk { get; set; }
    public bool CantAttack { get; set; }
    public int Keywords { get; set; }
    public int? Countdown { get; set; }
    public int StackCount { get; set; }
    public bool ActedThisTurn { get; set; }
    public bool AbilitiesLost { get; set; }
    public bool LastWordLost { get; set; }
}

public sealed class HandCardDto
{
    public CardRef Card { get; set; } = new();
    public int Boosts { get; set; }
    public int CostModifier { get; set; }
    public int TempCostDelta { get; set; }
    public int AtkMod { get; set; }
    public int DefMod { get; set; }
    public int KwMod { get; set; }
    /// <summary>融合したことがある札か。</summary>
    public bool Fused { get; set; }
    public bool FusedThisTurn { get; set; }
}

public sealed class LegalAction
{
    public string ActionType { get; set; } = "";
    public string? MoveKind { get; set; }
    public int? Index { get; set; }
    public int? CardId { get; set; }
    public string? CardName { get; set; }
    public int? Target { get; set; }
    public int? TargetCardId { get; set; }
    public string? TargetCardName { get; set; }
    public List<int>? Choices { get; set; }
    public string Label { get; set; } = "";
}

public sealed class SubmitActionRequest
{
    public int ExpectedSeq { get; set; }
    public string ActionType { get; set; } = "";
    public List<int>? ReturnIndices { get; set; }
    public string? MoveKind { get; set; }
    public int? Index { get; set; }
    public int? CardId { get; set; }
    public int? Target { get; set; }
    public int? TargetCardId { get; set; }
    public List<int>? Choices { get; set; }

    public override string ToString() => JsonSerializer.Serialize(this, ArenaJson.Options);
}

public sealed class SaveDeckRequest
{
    public string Name { get; set; } = "";
    public List<int> CardIds { get; set; } = [];
}

public sealed class SavedDeck
{
    public string Id { get; set; } = "";
    public string Name { get; set; } = "";
    public string CardClass { get; set; } = "";
    public List<int> CardIds { get; set; } = [];
}

public sealed class CreateAgentRequest
{
    public string Name { get; set; } = "";
    public string? SavedDeckId { get; set; }
}

public sealed class UpdateAgentRequest
{
    public string Name { get; set; } = "";
    public string? SavedDeckId { get; set; }
}

public sealed class AgentSummary
{
    public string Id { get; set; } = "";
    public int AgentIndex { get; set; }
    public string Name { get; set; } = "";
    public string DeckClass { get; set; } = "";
    public int Rating { get; set; }
    public int Wins { get; set; }
    public int Losses { get; set; }
    public int Draws { get; set; }
    public bool IsPastSeason { get; set; }
    public string? ArchivedAt { get; set; }
}

public sealed class CreateAgentResponse
{
    public AgentSummary Agent { get; set; } = new();
    public string ApiKey { get; set; } = "";
}
