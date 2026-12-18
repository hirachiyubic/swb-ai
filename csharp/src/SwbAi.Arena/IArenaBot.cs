using SwbAi.Core;

namespace SwbAi.Arena;

/// <summary>
/// SV AiRENA の生の state を見て手を選ぶ Bot（BC 方策など）。ArenaRunner は手番の行動選びにこれを使い、
/// 効果の対象選びなどは通常の IBot.Choose に任せる。
/// </summary>
public interface IArenaBot : IBot
{
    int ChooseArena(GameStateResponse state, GameView view, IReadOnlyList<ArenaCandidate> pool);
}
