using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>
/// SV AiRENA の生の state を見て手を選ぶ Bot（BC 方策・探索 Bot）。ArenaRunner は手番の行動選びにこれを使う。
/// </summary>
public interface IArenaBot : IBot
{
    int ChooseArena(GameStateResponse state, GameView view, IReadOnlyList<ArenaCandidate> pool);

    /// <summary>直前の ChooseArena で選んだ手に付ける効果の選択（相対番号、実行順）。null なら従来どおり IBot.Choose で決める。</summary>
    IReadOnlyList<int>? PlannedChoices => null;
}
