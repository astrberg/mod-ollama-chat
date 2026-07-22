#include "Log.h"
#include "Language.h"
#include "Player.h"
#include "Chat.h"
#include "Channel.h"
#include "PlayerbotAI.h"
#include "PlayerbotMgr.h"
#include "Config.h"
#include "Common.h"
#include "Guild.h"
#include "GuildMgr.h"
#include "ObjectAccessor.h"
#include "World.h"
#include "AiFactory.h"
#include "ChannelMgr.h"
#include <sstream>
#include <vector>
#include <fmt/core.h>
#include <nlohmann/json.hpp>
#include <thread>
#include <algorithm>
#include <random>
#include <cctype>
#include <chrono>
#include <regex>
#include <ctime>
#include "DatabaseEnv.h"
#include "mod-ollama-chat_handler.h"
static bool IsQuestOrTaskQuery(const std::string& msg)
{
    std::string lower = msg;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
    
    static const std::vector<std::string> keywords = {
        "quest", "task", "objective", "doing", "help", "group", "dungeon", "lfg",
        "kill", "collect", "item", "reward", "level", "exp", "where", "what to do",
        "what should", "what are you", "what do you", "need", "work", "boss"
    };

    for (const std::string& kw : keywords)
    {
        if (lower.find(kw) != std::string::npos)
            return true;
    }
    return false;
}


#include "mod-ollama-chat_api.h"
#include "mod-ollama-chat_personality.h"
#include "mod-ollama-chat_config.h"
#include "mod-ollama-chat-utilities.h"
#include "mod-ollama-chat_sentiment.h"
#include "mod-ollama-chat_rag.h"
#include <iomanip>
#include "SpellMgr.h"
#include "SpellInfo.h"
#include "SharedDefines.h"
#include "Group.h"
#include "Creature.h"
#include "GameObject.h"
#include "TravelMgr.h"
#include "TravelNode.h"
#include "ObjectMgr.h"
#include "QuestDef.h"

// For AzerothCore range checks
#include "GridNotifiersImpl.h"
#include "CellImpl.h"
#include "Map.h"
#include "GridNotifiers.h"

static bool StartsWithIgnoreCase(const std::string& str, const std::string& prefix)
{
    if (str.length() < prefix.length())
        return false;
    for (size_t i = 0; i < prefix.length(); ++i)
    {
        if (std::tolower(static_cast<unsigned char>(str[i])) != std::tolower(static_cast<unsigned char>(prefix[i])))
            return false;
    }
    return true;
}

// Forward declarations for internal helper functions.

static void TriggerEmote(Player* bot, std::string const& emoteName)
{
    if (!bot) return;
    uint32 emoteId = 0;
    if (emoteName == "wave") emoteId = EMOTE_ONESHOT_WAVE;
    else if (emoteName == "salute") emoteId = EMOTE_ONESHOT_SALUTE;
    else if (emoteName == "laugh") emoteId = EMOTE_ONESHOT_LAUGH;
    else if (emoteName == "cheer") emoteId = EMOTE_ONESHOT_CHEER;
    else if (emoteName == "applaud" || emoteName == "clap") emoteId = EMOTE_ONESHOT_APPLAUD;
    else if (emoteName == "yes" || emoteName == "nod") emoteId = EMOTE_ONESHOT_YES;
    else if (emoteName == "no" || emoteName == "shake") emoteId = EMOTE_ONESHOT_NO;
    else if (emoteName == "bow") emoteId = EMOTE_ONESHOT_BOW;
    else if (emoteName == "beg") emoteId = EMOTE_ONESHOT_BEG;
    else if (emoteName == "cry") emoteId = EMOTE_ONESHOT_CRY;
    else if (emoteName == "kneel") emoteId = EMOTE_ONESHOT_KNEEL;
    else if (emoteName == "point") emoteId = EMOTE_ONESHOT_POINT;
    else if (emoteName == "question") emoteId = EMOTE_ONESHOT_QUESTION;
    else if (emoteName == "roar") emoteId = EMOTE_ONESHOT_ROAR;
    else if (emoteName == "shout") emoteId = EMOTE_ONESHOT_SHOUT;
    else if (emoteName == "shy") emoteId = EMOTE_ONESHOT_SHY;
    else if (emoteName == "talk") emoteId = EMOTE_ONESHOT_TALK;
    else if (emoteName == "dance")
    {
        bot->SetUInt32Value(UNIT_NPC_EMOTESTATE, EMOTE_STATE_DANCE);
        return;
    }
    else if (emoteName == "stopdance")
    {
        bot->SetUInt32Value(UNIT_NPC_EMOTESTATE, 0);
        return;
    }
    else if (emoteName == "sit")    emoteId = EMOTE_ONESHOT_EAT;
    else if (emoteName == "sigh")   emoteId = EMOTE_ONESHOT_CRY;

    if (emoteId != 0)
    {
        bot->HandleEmoteCommand(emoteId);
    }
}

// ── Conversation Attention Lifecycle ─────────────────────────────────────
struct BotConvState { uint64_t partnerGuid; time_t expiresAt; };
static std::unordered_map<uint64_t, BotConvState> g_BotConversations;
static std::mutex g_BotConvMutex;

static void RefreshConversation(Player* bot, Player* partner, int durationSec = 40)
{
    if (!bot || !partner) return;
    std::lock_guard<std::mutex> lock(g_BotConvMutex);
    g_BotConversations[bot->GetGUID().GetRawValue()] = { partner->GetGUID().GetRawValue(), time(nullptr) + durationSec };
}

static void ExpireConversation(Player* bot, bool withEmote = true)
{
    if (!bot) return;
    {
        std::lock_guard<std::mutex> lock(g_BotConvMutex);
        g_BotConversations.erase(bot->GetGUID().GetRawValue());
    }
    if (withEmote && !bot->IsInCombat())
    {
        // 30% chance to wave/nod goodbye
        if (urand(0, 99) < 30)
        {
            uint32 emoteId = (urand(0, 1) == 0) ? EMOTE_ONESHOT_WAVE : EMOTE_ONESHOT_YES;
            bot->HandleEmoteCommand(emoteId);
        }
        bot->GetMotionMaster()->MovementExpired();
    }
}

bool IsInConversation(Player* bot)
{
    std::lock_guard<std::mutex> lock(g_BotConvMutex);
    auto it = g_BotConversations.find(bot->GetGUID().GetRawValue());
    if (it == g_BotConversations.end()) return false;
    if (time(nullptr) > it->second.expiresAt)
    {
        g_BotConversations.erase(it);
        return false;
    }
    return true;
}
// ─────────────────────────────────────────────────────────────────────────

// Idle ambient emote tracker: fires a subtle emote every 15-20s during attention window
static std::unordered_map<uint64_t, time_t> g_BotIdleEmoteNext;
static std::mutex g_IdleEmoteMutex;

static void TickIdleEmote(Player* bot)
{
    if (!bot || bot->IsInCombat()) return;
    uint64_t guid = bot->GetGUID().GetRawValue();
    time_t now = time(nullptr);
    {
        std::lock_guard<std::mutex> lock(g_IdleEmoteMutex);
        auto it = g_BotIdleEmoteNext.find(guid);
        if (it == g_BotIdleEmoteNext.end() || now < it->second) return;
        // Schedule next idle emote in 15-20 seconds
        g_BotIdleEmoteNext[guid] = now + 15 + urand(0, 5);
    }

    // Pick a subtle idle emote
    static const uint32 idleEmotes[] = {
        EMOTE_ONESHOT_QUESTION,  // scratches head
        EMOTE_ONESHOT_TALK,      // gestures
        EMOTE_ONESHOT_YES,       // nods
        EMOTE_ONESHOT_POINT,     // points
    };
    uint32 emoteId = idleEmotes[urand(0, 3)];
    bot->HandleEmoteCommand(emoteId);
}

static bool IsBotEligibleForChatChannelLocal(Player* bot, Player* player,
                                             ChatChannelSourceLocal source, Channel* channel = nullptr, Player* receiver = nullptr);
static 
std::string GenerateBotPrompt(Player* bot, std::string playerMessage, Player* player);
static std::string GenerateBotGameStateSnapshot(Player* bot, Player* player);

// Helper function to format class name for any player
static std::string FormatPlayerClass(uint8_t classId)
{
    switch (classId)
    {
        case CLASS_WARRIOR:      return "Warrior";
        case CLASS_PALADIN:      return "Paladin";
        case CLASS_HUNTER:       return "Hunter";
        case CLASS_ROGUE:        return "Rogue";
        case CLASS_PRIEST:       return "Priest";
        case CLASS_DEATH_KNIGHT: return "Death Knight";
        case CLASS_SHAMAN:       return "Shaman";
        case CLASS_MAGE:         return "Mage";
        case CLASS_WARLOCK:      return "Warlock";
        case CLASS_DRUID:        return "Druid";
        default:                 return "Unknown";
    }
}

// Helper function to format race name for any player
static std::string FormatPlayerRace(uint8_t raceId)
{
    switch (raceId)
    {
        case RACE_HUMAN:         return "Human";
        case RACE_ORC:           return "Orc";
        case RACE_DWARF:         return "Dwarf";
        case RACE_NIGHTELF:      return "Night Elf";
        case RACE_UNDEAD_PLAYER: return "Undead";
        case RACE_TAUREN:        return "Tauren";
        case RACE_GNOME:         return "Gnome";
        case RACE_TROLL:         return "Troll";
        case RACE_BLOODELF:      return "Blood Elf";
        case RACE_DRAENEI:       return "Draenei";
        default:                 return "Unknown";
    }
}

const char* ChatChannelSourceLocalStr[] =
{
    "Undefined",  // 0
    "Say",        // 1
    "Party",      // 2
    "Raid",       // 3
    "Guild",      // 4
    "Officer",    // 5
    "Yell",       // 6
    "Whisper",    // 7
    "Unknown8",   // 8
    "Unknown9",   // 9
    "Unknown10",  // 10
    "Unknown11",  // 11
    "Unknown12",  // 12
    "Unknown13",  // 13
    "Unknown14",  // 14
    "Unknown15",  // 15
    "Unknown16",  // 16
    "General"     // 17
};

std::string GetConversationEntryKey(uint64_t botGuid, uint64_t playerGuid, const std::string& playerMessage, const std::string& botReply)
{
    // Use a combination that guarantees uniqueness
    return SafeFormat("{}:{}:{}:{}", botGuid, playerGuid, playerMessage, botReply);
}

std::string rtrim(const std::string& s)
{
    const std::string whitespace = " \t\n\r,.!?;:";
    size_t end = s.find_last_not_of(whitespace);
    return (end == std::string::npos) ? "" : s.substr(0, end + 1);
}

ChatChannelSourceLocal GetChannelSourceLocal(uint32_t type)
{
    switch (type)
    {
        case CHAT_MSG_SAY:
            return SRC_SAY_LOCAL;
        case CHAT_MSG_PARTY:
        case CHAT_MSG_PARTY_LEADER:
            return SRC_PARTY_LOCAL;
        case CHAT_MSG_RAID:
        case CHAT_MSG_RAID_LEADER:
        case CHAT_MSG_RAID_WARNING:
            return SRC_RAID_LOCAL;
        case CHAT_MSG_GUILD:
            return SRC_GUILD_LOCAL;
        case CHAT_MSG_OFFICER:
            return SRC_OFFICER_LOCAL;
        case CHAT_MSG_YELL:
            return SRC_YELL_LOCAL;
        case CHAT_MSG_WHISPER:
        case CHAT_MSG_WHISPER_FOREIGN:
        case CHAT_MSG_WHISPER_INFORM:
            return SRC_WHISPER_LOCAL;
        case CHAT_MSG_CHANNEL:
            return SRC_GENERAL_LOCAL;
        default:
            return SRC_UNDEFINED_LOCAL;
    }
}

Channel* GetValidChannel(uint32_t teamId, const std::string& channelName, Player* player)
{
    ChannelMgr* cMgr = ChannelMgr::forTeam(static_cast<TeamId>(teamId));
    Channel* channel = cMgr->GetChannel(channelName, player);
    if (!channel)
    {
        if(g_DebugEnabled)
        {
            LOG_ERROR("server.loading", "[Ollama Chat] Channel '{}' not found for team {}", channelName, teamId);
        }
    }
    return channel;
}

bool PlayerBotChatHandler::OnPlayerCanUseChat(Player* player, uint32_t type, uint32_t lang, std::string& msg)
{
    if (!g_Enable)
        return true;

    ChatChannelSourceLocal sourceLocal = GetChannelSourceLocal(type);
    ProcessChat(player, type, lang, msg, sourceLocal, nullptr, nullptr);
    return true;
}

bool PlayerBotChatHandler::OnPlayerCanUseChat(Player* player, uint32_t type, uint32_t lang, std::string& msg, Group* /*group*/)
{
    if (!g_Enable)
        return true;

    ChatChannelSourceLocal sourceLocal = GetChannelSourceLocal(type);
    ProcessChat(player, type, lang, msg, sourceLocal, nullptr, nullptr);
    return true;
}

bool PlayerBotChatHandler::OnPlayerCanUseChat(Player* player, uint32_t type, uint32_t lang, std::string& msg, Guild* /*guild*/)
{
    if (!g_Enable)
        return true;

    ChatChannelSourceLocal sourceLocal = GetChannelSourceLocal(type);
    ProcessChat(player, type, lang, msg, sourceLocal, nullptr, nullptr);
    return true;
}

bool PlayerBotChatHandler::OnPlayerCanUseChat(Player* player, uint32_t type, uint32_t lang, std::string& msg, Channel* channel)
{
    if (!g_Enable)
        return true;

    ChatChannelSourceLocal sourceLocal = GetChannelSourceLocal(type);
    ProcessChat(player, type, lang, msg, sourceLocal, channel, nullptr);
    return true;
}

bool PlayerBotChatHandler::OnPlayerCanUseChat(Player* player, uint32_t type, uint32_t lang, std::string& msg, Player* receiver)
{
    // Only process if our module is enabled
    if (!g_Enable)
        return true;

    if (type == CHAT_MSG_WHISPER)
    {
        // Check if this is a valid whisper to a bot
        if (!receiver || !player || player == receiver)
            return true;

        // Check if sender is a bot - if so, don't trigger Ollama responses for bot-to-bot whispers
        PlayerbotAI* senderAI = PlayerbotsMgr::instance().GetPlayerbotAI(player);
        if (senderAI && senderAI->IsBotAI())
        {
            return true;
        }

        PlayerbotAI* receiverAI = PlayerbotsMgr::instance().GetPlayerbotAI(receiver);
        if (!receiverAI || !receiverAI->IsBotAI())
            return true;
    }

    if (g_DebugEnabled)
    {
        LOG_INFO("server.loading", "[Ollama Chat] OnPlayerCanUseChat called: player={}, type={}, receiver={}",
            player->GetName(), type, receiver ? receiver->GetName() : "null");
    }

    // Process the chat immediately in OnPlayerCanUseChat to prevent double processing
    ChatChannelSourceLocal sourceLocal = GetChannelSourceLocal(type);
    ProcessChat(player, type, lang, msg, sourceLocal, nullptr, receiver);

    // Return false to prevent the message from being processed again in OnPlayerChat
    return true;
}

void AppendBotConversation(uint64_t botGuid, uint64_t playerGuid, const std::string& playerMessage, const std::string& botReply)
{
    std::lock_guard<std::mutex> lock(g_ConversationHistoryMutex);
    auto& playerHistory = g_BotConversationHistory[botGuid][playerGuid];
    playerHistory.push_back({ playerMessage, botReply });
    while (playerHistory.size() > g_MaxConversationHistory)
    {
        playerHistory.pop_front();
    }

}

void SaveBotConversationHistoryToDB()
{
    std::lock_guard<std::mutex> lock(g_ConversationHistoryMutex);

    for (const auto& [botGuid, playerMap] : g_BotConversationHistory) {
        for (const auto& [playerGuid, history] : playerMap) {
            for (const auto& pair : history) {
                const std::string& playerMessage = pair.first;
                const std::string& botReply = pair.second;

                std::string escPlayerMsg = playerMessage;
                CharacterDatabase.EscapeString(escPlayerMsg);

                std::string escBotReply = botReply;
                CharacterDatabase.EscapeString(escBotReply);

                CharacterDatabase.Execute(SafeFormat(
                    "INSERT IGNORE INTO mod_ollama_chat_history (bot_guid, player_guid, timestamp, player_message, bot_reply) "
                    "VALUES ({}, {}, NOW(), '{}', '{}')",
                    botGuid, playerGuid, escPlayerMsg, escBotReply));
            }
        }
    }

    // Cleanup: keep only the N most recent entries per bot/player pair
    std::string cleanupQuery = R"SQL(
        DELETE FROM mod_ollama_chat_history
        WHERE id IN (
            SELECT id FROM (
                SELECT id,
                       ROW_NUMBER() OVER (
                           PARTITION BY bot_guid, player_guid
                           ORDER BY timestamp DESC
                       ) as rn
                FROM mod_ollama_chat_history
            ) ranked
            WHERE rn > {}
        );
    )SQL";
    CharacterDatabase.Execute(SafeFormat(cleanupQuery, g_MaxConversationHistory));
}

// Called when a bot sends a message (random chatter or other bot-initiated messages)
// This triggers other bots to potentially reply
void ProcessBotChatMessage(Player* bot, const std::string& msg, ChatChannelSourceLocal sourceLocal, Channel* channel, bool isReplyToBot /* = false */)
{
    if (!bot || msg.empty())
        return;

    if (isReplyToBot)
    {
        if (g_DebugEnabled)
            LOG_INFO("server.loading", "[Ollama Chat] ProcessBotChatMessage: Bot {} message is a reply to another bot - ending chain reaction", bot->GetName());
        return;
    }
        
    // If channel is nullptr but this is a channel-type message, try to find the channel
    if (!channel && sourceLocal == SRC_GENERAL_LOCAL)
    {
        // Look up the General channel for this bot's faction
        std::string channelName = "General";
        ChannelMgr* cMgr = ChannelMgr::forTeam(bot->GetTeamId());
        if (cMgr)
        {
            channel = cMgr->GetChannel(channelName, bot);
            if (g_DebugEnabled)
            {
                if (channel)
                    LOG_INFO("server.loading", "[Ollama Chat] ProcessBotChatMessage: Found General channel for bot {}", bot->GetName());
                else
                    LOG_ERROR("server.loading", "[Ollama Chat] ProcessBotChatMessage: Could not find General channel for bot {}", bot->GetName());
            }
        }
    }
    
    // Validate that bot is actually in the relevant chat group before triggering replies
    bool canSendMessage = false;
    switch (sourceLocal)
    {
        case SRC_SAY_LOCAL:
        case SRC_YELL_LOCAL:
            // Distance checks will be applied during eligibility filtering
            canSendMessage = true;
            break;
            
        case SRC_GENERAL_LOCAL:
            // Must have a channel object
            canSendMessage = (channel != nullptr);
            if (!canSendMessage && g_DebugEnabled)
                LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot send to General - no channel found", bot->GetName());
            break;
            
        case SRC_GUILD_LOCAL:
        case SRC_OFFICER_LOCAL:
            // Must be in a guild with at least one real player online
            if (bot->GetGuildId() != 0)
            {
                Guild* guild = sGuildMgr->GetGuildById(bot->GetGuildId());
                if (guild)
                {
                    // Check if any real (non-bot) players are online in this guild
                    bool hasRealPlayer = false;
                    for (auto const& pair : ObjectAccessor::GetPlayers())
                    {
                        Player* member = pair.second;
                        if (member && member->GetGuildId() == bot->GetGuildId())
                        {
                            if (!PlayerbotsMgr::instance().GetPlayerbotAI(member))
                            {
                                hasRealPlayer = true;
                                break;
                            }
                        }
                    }
                    canSendMessage = hasRealPlayer;
                    if (!canSendMessage && g_DebugEnabled)
                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} cannot send to Guild - no real players online in guild", bot->GetName());
                }
                else
                {
                    canSendMessage = false;
                    if (g_DebugEnabled)
                        LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot send to Guild - guild not found", bot->GetName());
                }
            }
            else
            {
                canSendMessage = false;
                if (g_DebugEnabled)
                    LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot send to Guild - not in a guild", bot->GetName());
            }
            break;
            
        case SRC_PARTY_LOCAL:
        case SRC_RAID_LOCAL:
            // Must be in a group with at least one real player
            if (bot->GetGroup())
            {
                Group* group = bot->GetGroup();
                bool hasRealPlayer = false;
                for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
                {
                    Player* member = ref->GetSource();
                    if (member && !PlayerbotsMgr::instance().GetPlayerbotAI(member))
                    {
                        hasRealPlayer = true;
                        break;
                    }
                }
                canSendMessage = hasRealPlayer;
                if (!canSendMessage && g_DebugEnabled)
                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} cannot send to Party - no real players in group", bot->GetName());
            }
            else
            {
                canSendMessage = false;
                if (g_DebugEnabled)
                    LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot send to Party - not in a group", bot->GetName());
            }
            break;
            
        case SRC_WHISPER_LOCAL:
            // Whispers are handled separately
            canSendMessage = true;
            break;
            
        default:
            canSendMessage = true;
            break;
    }
    
    if (!canSendMessage)
    {
        if (g_DebugEnabled)
            LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot send message to {} - validation failed", 
                    bot->GetName(), ChatChannelSourceLocalStr[sourceLocal]);
        return;
    }
        
    // Convert ChatChannelSourceLocal back to chat type for ProcessChat
    uint32_t type = 0;
    switch (sourceLocal)
    {
        case SRC_SAY_LOCAL: type = CHAT_MSG_SAY; break;
        case SRC_YELL_LOCAL: type = CHAT_MSG_YELL; break;
        case SRC_PARTY_LOCAL: type = CHAT_MSG_PARTY; break;
        case SRC_RAID_LOCAL: type = CHAT_MSG_RAID; break;
        case SRC_GUILD_LOCAL: type = CHAT_MSG_GUILD; break;
        case SRC_OFFICER_LOCAL: type = CHAT_MSG_OFFICER; break;
        case SRC_WHISPER_LOCAL: type = CHAT_MSG_WHISPER; break;
        case SRC_GENERAL_LOCAL: type = CHAT_MSG_CHANNEL; break;
        default: type = CHAT_MSG_SAY; break;
    }
    
    std::string mutableMsg = msg; // ProcessChat takes non-const reference
    uint32_t lang = bot->GetTeamId() == TEAM_ALLIANCE ? LANG_COMMON : LANG_ORCISH;
    
    // Call the main ProcessChat function with bot as sender
    PlayerBotChatHandler::ProcessChat(bot, type, lang, mutableMsg, sourceLocal, channel, nullptr);
}

std::string GetBotHistoryPrompt(uint64_t botGuid, uint64_t playerGuid, std::string playerMessage)
{
    if(!g_EnableChatHistory)
    {
        return "";
    }
    
    std::lock_guard<std::mutex> lock(g_ConversationHistoryMutex);

    std::string result;
    const auto botIt = g_BotConversationHistory.find(botGuid);
    if (botIt == g_BotConversationHistory.end())
        return result;
    const auto playerIt = botIt->second.find(playerGuid);
    if (playerIt == botIt->second.end())
        return result;

    Player* player = ObjectAccessor::FindPlayer(ObjectGuid(playerGuid));
    std::string playerName = player ? player->GetName() : "The player";

    result += SafeFormat(g_ChatHistoryHeaderTemplate, fmt::arg("player_name", playerName));

    for (const auto& entry : playerIt->second) {
        result += SafeFormat(g_ChatHistoryLineTemplate,
            fmt::arg("player_name", playerName),
            fmt::arg("player_message", entry.first),
            fmt::arg("bot_reply", entry.second)
        );
    }

    result += SafeFormat(g_ChatHistoryFooterTemplate,
        fmt::arg("player_name", playerName),
        fmt::arg("player_message", playerMessage)
    );

    return result;
}

// --- Helper: Spells ---
std::string ChatHandler_GetBotSpellInfo(Player* bot)
{
    // Map to store highest rank of each spell: spell name -> (spellId, rank, costText)
    std::map<std::string, std::tuple<uint32, uint32, std::string>> uniqueSpells;
    
    for (const auto& spellPair : bot->GetSpellMap())
    {
        uint32 spellId = spellPair.first;
        const SpellInfo* spellInfo = sSpellMgr->GetSpellInfo(spellId);
        if (!spellInfo || spellInfo->Attributes & SPELL_ATTR0_PASSIVE)
            continue;
        if (spellInfo->SpellFamilyName == SPELLFAMILY_GENERIC)
            continue;
        if (bot->HasSpellCooldown(spellId))
            continue;
        
        const char* name = spellInfo->SpellName[0];
        if (!name || !*name)
            continue;
        
        std::string costText;
        if (spellInfo->ManaCost || spellInfo->ManaCostPercentage)
        {
            switch (spellInfo->PowerType)
            {
                case POWER_MANA: costText = std::to_string(spellInfo->ManaCost) + " mana"; break;
                case POWER_RAGE: costText = std::to_string(spellInfo->ManaCost) + " rage"; break;
                case POWER_FOCUS: costText = std::to_string(spellInfo->ManaCost) + " focus"; break;
                case POWER_ENERGY: costText = std::to_string(spellInfo->ManaCost) + " energy"; break;
                case POWER_RUNIC_POWER: costText = std::to_string(spellInfo->ManaCost) + " runic power"; break;
                default: costText = std::to_string(spellInfo->ManaCost) + " unknown resource"; break;
            }
        }
        else
        {
            costText = "no cost";
        }
        
        // Get base spell name (without rank)
        std::string spellName = name;
        uint32 rank = spellInfo->GetRank();
        
        // Check if we already have this spell, and if so, only keep the highest rank
        auto it = uniqueSpells.find(spellName);
        if (it == uniqueSpells.end())
        {
            // First time seeing this spell
            uniqueSpells[spellName] = std::make_tuple(spellId, rank, costText);
        }
        else
        {
            // We've seen this spell before, check if this is a higher rank
            uint32 existingRank = std::get<1>(it->second);
            if (rank > existingRank)
            {
                // Replace with higher rank
                uniqueSpells[spellName] = std::make_tuple(spellId, rank, costText);
            }
        }
    }
    
    // Build the output string from unique spells — cap at 12 to avoid token bloat
    std::ostringstream spellSummary;
    int spellCount = 0;
    const int MAX_SPELLS = 12;
    for (const auto& [spellName, spellData] : uniqueSpells)
    {
        if (spellCount++ >= MAX_SPELLS) break;
        uint32 rank = std::get<1>(spellData);
        const std::string& costText = std::get<2>(spellData);
        
        spellSummary << "**" << spellName << "**";
        if (rank > 0)
        {
            spellSummary << " (Rank " << rank << ")";
        }
        spellSummary << " - Costs " << costText << "\n";
    }
    return spellSummary.str();
}

// --- Helper: Group info ---
std::vector<std::string> ChatHandler_GetGroupStatus(Player* bot)
{
    std::vector<std::string> info;
    if (!bot || !bot->GetGroup()) return info;
    Group* group = bot->GetGroup();
    for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
    {
        Player* member = ref->GetSource();
        if (!member || !member->GetMap()) continue;
        if(bot == member) continue;
        float dist = bot->GetDistance(member);
        std::string beingAttacked = "";
        if (Unit* attacker = member->GetVictim())
        {
            beingAttacked = " [Under Attack by " + attacker->GetName() +
                            ", Level: " + std::to_string(attacker->GetLevel()) + ", HP: " + std::to_string(attacker->GetHealth()) +
                            "/" + std::to_string(attacker->GetMaxHealth()) + ")]";
        }
        std::string className = FormatPlayerClass(member->getClass());
        std::string raceName = FormatPlayerRace(member->getRace());
        info.push_back(
            member->GetName() +
            " (Level: " + std::to_string(member->GetLevel()) +
            ", Class: " + className +
            ", Race: " + raceName +
            ", HP: " + std::to_string(member->GetHealth()) + "/" + std::to_string(member->GetMaxHealth()) +
            ", Dist: " + std::to_string(dist) + ")" + beingAttacked
        );

    }
    return info;
}

// --- Helper: Visible players ---
std::vector<std::string> ChatHandler_GetVisiblePlayers(Player* bot, float radius = 40.0f)
{
    std::vector<std::string> players;
    if (!bot || !bot->GetMap()) return players;
    for (auto const& pair : ObjectAccessor::GetPlayers())
    {
        Player* player = pair.second;
        if (!player || player == bot) continue;
        if (!player->IsInWorld() || player->IsGameMaster()) continue;
        if (player->GetMap() != bot->GetMap()) continue;
        if (!bot->IsWithinDistInMap(player, radius)) continue;
        if (!bot->IsWithinLOS(player->GetPositionX(), player->GetPositionY(), player->GetPositionZ())) continue;
        float dist = bot->GetDistance(player);
        std::string faction = (player->GetTeamId() == TEAM_ALLIANCE ? "Alliance" : "Horde");
        std::string className = FormatPlayerClass(player->getClass());
        std::string raceName = FormatPlayerRace(player->getRace());
        players.push_back(
            "Player: " + player->GetName() +
            " (Level: " + std::to_string(player->GetLevel()) +
            ", Class: " + className +
            ", Race: " + raceName +
            ", Faction: " + faction +
            ", Distance: " + std::to_string(dist) + ")"
        );

    }
    return players;
}

// --- Helper: Visible locations/objects (creatures and gameobjects) ---
std::vector<std::string> ChatHandler_GetVisibleLocations(Player* bot, float radius = 40.0f)
{
    std::vector<std::string> visible;
    if (!bot || !bot->GetMap()) return visible;
    Map* map = bot->GetMap();
    for (auto const& pair : map->GetCreatureBySpawnIdStore())
    {
        Creature* c = pair.second;
        if (!c) continue;
        if (c->GetGUID() == bot->GetGUID()) continue;
        if (!bot->IsWithinDistInMap(c, radius)) continue;
        if (!bot->IsWithinLOS(c->GetPositionX(), c->GetPositionY(), c->GetPositionZ())) continue;
        if (c->IsPet() || c->IsTotem()) continue;
        std::string type;
        if (c->isDead()) type = "DEAD";
        else if (c->IsHostileTo(bot)) type = "ENEMY";
        else if (c->IsFriendlyTo(bot)) type = "FRIENDLY";
        else type = "NEUTRAL";
        float dist = bot->GetDistance(c);
        visible.push_back(
            type + ": " + c->GetName() +
            ", Level: " + std::to_string(c->GetLevel()) +
            ", HP: " + std::to_string(c->GetHealth()) + "/" + std::to_string(c->GetMaxHealth()) +
            ", Distance: " + std::to_string(dist) + ")"
        );
    }
    for (auto const& pair : map->GetGameObjectBySpawnIdStore())
    {
        GameObject* go = pair.second;
        if (!go) continue;
        if (!bot->IsWithinDistInMap(go, radius)) continue;
        if (!bot->IsWithinLOS(go->GetPositionX(), go->GetPositionY(), go->GetPositionZ())) continue;
        float dist = bot->GetDistance(go);
        visible.push_back(
            go->GetName() +
            ", Type: " + std::to_string(go->GetGoType()) +
            ", Distance: " + std::to_string(dist) + ")"
        );
    }
    return visible;
}

// --- Helper: Combat summary ---
std::string ChatHandler_GetCombatSummary(Player* bot)
{
    std::ostringstream oss;
    bool inCombat = bot->IsInCombat();
    Unit* victim = bot->GetVictim();

    // Class-specific resource reporting
    auto classId = bot->getClass();

    auto printResource = [&](std::ostringstream& oss) {
        switch (classId)
        {
            case CLASS_WARRIOR:
                oss << ", Rage: " << bot->GetPower(POWER_RAGE) << "/" << bot->GetMaxPower(POWER_RAGE);
                break;
            case CLASS_ROGUE:
                oss << ", Energy: " << bot->GetPower(POWER_ENERGY) << "/" << bot->GetMaxPower(POWER_ENERGY);
                break;
            case CLASS_DEATH_KNIGHT:
                oss << ", Runic Power: " << bot->GetPower(POWER_RUNIC_POWER) << "/" << bot->GetMaxPower(POWER_RUNIC_POWER);
                break;
            case CLASS_HUNTER:
                oss << ", Focus: " << bot->GetPower(POWER_FOCUS) << "/" << bot->GetMaxPower(POWER_FOCUS);
                break;
            default: // Mana classes
                if (bot->GetMaxPower(POWER_MANA) > 0)
                    oss << ", Mana: " << bot->GetPower(POWER_MANA) << "/" << bot->GetMaxPower(POWER_MANA);
                break;
        }
    };

    if (inCombat)
    {
        oss << "IN COMBAT: ";
        if (victim)
        {
            oss << "Target: " << victim->GetName()
                << ", Level: " << victim->GetLevel()
                << ", HP: " << victim->GetHealth() << "/" << victim->GetMaxHealth();
        }
        else
        {
            oss << "No current target";
        }
        oss << ". ";
        printResource(oss);
    }
    else
    {
        oss << "NOT IN COMBAT. ";
        printResource(oss);
    }
    return oss.str();
}


// --- Helper: Player quest info (for sharing context with bot) ---
static std::string ChatHandler_GetPlayerQuestInfo(Player* player)
{
    if (!player) return "";
    std::string quests;
    for (auto const& [questId, qsd] : player->getQuestStatusMap())
    {
        Quest const* quest = sObjectMgr->GetQuestTemplate(questId);
        if (!quest) continue;
        if (qsd.Status == QUEST_STATUS_NONE || qsd.Status == QUEST_STATUS_REWARDED) continue;

        std::string title = quest->GetTitle();
        if (auto const* locale = sObjectMgr->GetQuestLocale(questId))
        {
            int locIdx = player->GetSession()->GetSessionDbLocaleIndex();
            if (locIdx >= 0)
                ObjectMgr::GetLocaleString(locale->Title, locIdx, title);
        }

        std::string statusText;
        switch (qsd.Status)
        {
            case QUEST_STATUS_COMPLETE:   statusText = "complete (ready to turn in)"; break;
            case QUEST_STATUS_INCOMPLETE: statusText = "in progress"; break;
            case QUEST_STATUS_FAILED:     statusText = "failed"; break;
            default:                      statusText = "in progress"; break;
        }
        quests += "Quest \"" + title + "\" is " + statusText + "\n";
    }
    return quests;
}

static std::string GenerateBotGameStateSnapshot(Player* bot, Player* player)
{
    // Prepare each section
    std::string combat = ChatHandler_GetCombatSummary(bot);

    std::string group;
    std::vector<std::string> groupInfo = ChatHandler_GetGroupStatus(bot);
    if (!groupInfo.empty()) {
        group += "Group members:\n";
        for (const auto& entry : groupInfo) group += " - " + entry + "\n";
    }

    std::string spells = ChatHandler_GetBotSpellInfo(bot);

    std::string quests;
    for (auto const& [questId, qsd] : bot->getQuestStatusMap())
    {
        // look up the template
        Quest const* quest = sObjectMgr->GetQuestTemplate(questId);
        if (!quest)
            continue;

        // get the English title as a fallback
        std::string title = quest->GetTitle();

        // then, if we have a locale record, overwrite it
        if (auto const* locale = sObjectMgr->GetQuestLocale(questId))
        {
            int locIdx = bot->GetSession()->GetSessionDbLocaleIndex();
            if (locIdx >= 0)
                ObjectMgr::GetLocaleString(locale->Title, locIdx, title);
        }

        // Convert quest status to readable string
        std::string statusText;
        switch (qsd.Status)
        {
            case QUEST_STATUS_NONE:       statusText = "not started"; break;
            case QUEST_STATUS_COMPLETE:   statusText = "complete (ready to turn in)"; break;
            case QUEST_STATUS_INCOMPLETE: statusText = "in progress"; break;
            case QUEST_STATUS_FAILED:     statusText = "failed"; break;
            case QUEST_STATUS_REWARDED:   statusText = "completed and rewarded"; break;
            default:                      statusText = "unknown"; break;
        }

        quests += "Quest \"" + title + "\" is " + statusText + "\n";
    }

    std::string los;
    std::vector<std::string> losLocs = ChatHandler_GetVisibleLocations(bot);
    if (!losLocs.empty()) {
        for (const auto& entry : losLocs) los += " - " + entry + "\n";
    }

    std::string players;
    std::vector<std::string> nearbyPlayers = ChatHandler_GetVisiblePlayers(bot);
    if (!nearbyPlayers.empty()) {
        for (const auto& entry : nearbyPlayers) players += " - " + entry + "\n";
    }

    // Player quest log
    std::string playerQuests = ChatHandler_GetPlayerQuestInfo(player);

    // Detect shared quests (bot and player both have same quest in progress)
    std::string sharedQuests;
    if (player)
    {
        for (auto const& [questId, qsd] : bot->getQuestStatusMap())
        {
            if (qsd.Status != QUEST_STATUS_INCOMPLETE && qsd.Status != QUEST_STATUS_COMPLETE) continue;
            auto const& playerQuestMap = player->getQuestStatusMap();
            auto it = playerQuestMap.find(questId);
            if (it != playerQuestMap.end() &&
                (it->second.Status == QUEST_STATUS_INCOMPLETE || it->second.Status == QUEST_STATUS_COMPLETE))
            {
                Quest const* quest = sObjectMgr->GetQuestTemplate(questId);
                if (quest)
                {
                    std::string title = quest->GetTitle();
                    sharedQuests += "\"" + title + "\" ";
                }
            }
        }
    }
    if (!sharedQuests.empty())
        sharedQuests = "SHARED QUESTS (you and the player are both on): " + sharedQuests + "\n";

    // Use template
    return SafeFormat(
        g_ChatBotSnapshotTemplate,
        fmt::arg("combat", combat),
        fmt::arg("group", group),
        fmt::arg("spells", spells),
        fmt::arg("quests", quests),
        fmt::arg("player_quests", playerQuests),
        fmt::arg("shared_quests", sharedQuests),
        fmt::arg("los", los),
        fmt::arg("players", players)
    );
}


void PlayerBotChatHandler::ProcessChat(Player* player, uint32_t /*type*/, uint32_t lang, std::string& msg, ChatChannelSourceLocal sourceLocal, Channel* channel, Player* receiver)
{
    if (player == nullptr) {
        LOG_ERROR("server.loading", "[Ollama Chat] ProcessChat: player is null");
        return;
    }
    if (msg.empty()) {
        return;
    }
    if (lang == LANG_ADDON) return;
    std::string chanName = (channel != nullptr) ? channel->GetName() : "Unknown";
    uint32_t channelId = (channel != nullptr) ? channel->GetChannelId() : 0;
    std::string receiverName = (receiver != nullptr) ? receiver->GetName() : "None";
    if(g_DebugEnabled)
    {
        LOG_INFO("server.loading",
                "[Ollama Chat] Player {} sent msg: '{}' | Source: {} | Channel Name: {} | Channel ID: {} | Receiver: {}",
                player->GetName(), msg, (int)sourceLocal, chanName, channelId, receiverName);
    }


    auto startsWithWord = [](const std::string& text, const std::string& word) {
        if (text.size() < word.size()) return false;
        if (text.compare(0, word.size(), word) != 0) return false;
        // If exact length match or next char is whitespace/punctuation, it's a word
        return text.size() == word.size() || !std::isalnum((unsigned char)text[word.size()]);
    };

    std::string trimmedMsg = rtrim(msg);
    for (const std::string& blacklist : g_BlacklistCommands)
    {
        if (startsWithWord(trimmedMsg, blacklist))
        {
            if (g_DebugEnabled)
                LOG_INFO("server.loading",
                         "[Ollama Chat] Message starts with '{}' (blacklisted). Skipping bot responses.",
                         blacklist);
            return;
        }
    }
    
    // Check if this channel type is disabled
    if (sourceLocal == SRC_GENERAL_LOCAL && g_DisableForCustomChannels)
    {
        if (g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Custom channels are disabled, skipping");
        }
        return;
    }
    
    if ((sourceLocal == SRC_SAY_LOCAL || sourceLocal == SRC_YELL_LOCAL) && g_DisableForSayYell)
    {
        if (g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Say/Yell channels are disabled, skipping");
        }
        return;
    }
    
    if ((sourceLocal == SRC_GUILD_LOCAL || sourceLocal == SRC_OFFICER_LOCAL) && g_DisableForGuild)
    {
        if (g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Guild channels are disabled, skipping");
        }
        return;
    }
    
    if ((sourceLocal == SRC_PARTY_LOCAL || sourceLocal == SRC_RAID_LOCAL) && g_DisableForParty)
    {
        if (g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Party/Raid channels are disabled, skipping");
        }
        return;
    }
             
    PlayerbotAI* senderAI = PlayerbotsMgr::instance().GetPlayerbotAI(player);
    bool senderIsBot = (senderAI && senderAI->IsBotAI());
    
    std::vector<Player*> eligibleBots;
    
    // Handle different chat sources differently
    if (sourceLocal == SRC_WHISPER_LOCAL && receiver != nullptr)
    {
        // Check if whisper replies are disabled
        if (!g_EnableWhisperReplies)
        {
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Whisper replies are disabled, skipping");
            }
            return;
        }
        
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Processing whisper from {} to {}", 
                    player->GetName(), receiver->GetName());
        }
        
        // Skip bot-to-bot whispers to prevent Ollama responses
        if (senderIsBot)
        {
            return;
        }
        
        // For whispers, only the receiver bot can respond (if it's a bot)
        PlayerbotAI* receiverAI = PlayerbotsMgr::instance().GetPlayerbotAI(receiver);
        if (receiverAI && receiverAI->IsBotAI())
        {
            eligibleBots.push_back(receiver);
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] Found eligible bot {} for whisper", receiver->GetName());
            }
        }
        else if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Whisper target {} is not a bot or has no AI", receiver->GetName());
        }
    }
    else if (channel != nullptr)
    {
        // For channel chat, find all bots that are in the same channel instance
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Processing channel message in '{}' (ID: {})", 
                    channel->GetName(), channel->GetChannelId());
        }
        
        // Verify the original channel is valid before proceeding
        if (!channel)
        {
            if(g_DebugEnabled)
            {
                LOG_ERROR("server.loading", "[Ollama Chat] Channel is null, cannot process channel message");
            }
            return;
        }
        
        // For channel chat, simply find all bots in the same zone as the player
        auto const& allPlayers = ObjectAccessor::GetPlayers();
        for (auto const& itr : allPlayers)
        {
            Player* candidate = itr.second;
            if (!candidate || candidate == player)
                continue;
                
            // Skip non-bots early
            PlayerbotAI* candidateAI = PlayerbotsMgr::instance().GetPlayerbotAI(candidate);
            if (!candidateAI || !candidateAI->IsBotAI())
                continue;
            
            // Check if this is a local or global channel
            bool isLocalChannel = (channel->GetName().find("General -") != std::string::npos || 
                                  channel->GetName().find("Trade -") != std::string::npos ||
                                  channel->GetName().find("LocalDefense -") != std::string::npos);
            
            bool isGlobalChannel = (channel->GetName().find("World") != std::string::npos || channel->GetName().find("LookingForGroup") != std::string::npos);
        
            // For local channels, bot must be in same zone as player
            if (isLocalChannel)
            {
                // ZONE CHECK: Bot must be in exact same zone as player
                if (candidate->GetZoneId() != player->GetZoneId())
                {
                    if(g_DebugEnabled)
                    {
                        //LOG_ERROR("server.loading", "[Ollama Chat] Bot {} FAILED zone check - Bot zone: {}, Player zone: {}, Channel: '{}'", candidate->GetName(), candidate->GetZoneId(), player->GetZoneId(), channel->GetName());
                    }
                    continue; // SKIP this bot - wrong zone
                }
            }
            // For global channels like World, no zone restriction
            
            // CHANNEL MEMBERSHIP CHECK: Bot must actually be in the channel
            if (!candidate->IsInChannel(channel))
            {
                if(g_DebugEnabled)
                {
                    //LOG_INFO("server.loading", "[Ollama Chat] Bot {} not in channel '{}', skipping", candidate->GetName(), channel->GetName());
                }
                continue;
            }
            
            // FACTION CHECK: For non-global channels, ensure same faction
            if (candidate->GetTeamId() != player->GetTeamId())
            {
                if (!isGlobalChannel)
                {
                    if(g_DebugEnabled)
                    {
                        //LOG_ERROR("server.loading", "[Ollama Chat] Bot {} FAILED faction check - Bot: {}, Player: {}, Channel: '{}'", candidate->GetName(), (int)candidate->GetTeamId(), (int)player->GetTeamId(), channel->GetName());
                    }
                    continue; // SKIP this bot - wrong faction
                }
            }
            
            // CHANNEL MEMBERSHIP CHECK: Verify bot is actually in the channel
            if (!candidate->IsInChannel(channel))
            {
                if(g_DebugEnabled)
                {
                    //LOG_ERROR("server.loading", "[Ollama Chat] Bot {} FAILED channel membership check - Not in channel '{}'", candidate->GetName(), channel->GetName());
                }
                continue; // SKIP this bot - not in the channel
            }
            
            // REAL PLAYER CHECK: Channel must have at least one real player
            bool hasRealPlayerInChannel = false;
            for (auto const& playerItr : allPlayers)
            {
                Player* potentialRealPlayer = playerItr.second;
                if (potentialRealPlayer && potentialRealPlayer->IsInChannel(channel))
                {
                    PlayerbotAI* realPlayerAI = PlayerbotsMgr::instance().GetPlayerbotAI(potentialRealPlayer);
                    if (!realPlayerAI || !realPlayerAI->IsBotAI())
                    {
                        hasRealPlayerInChannel = true;
                        break;
                    }
                }
            }
            
            if (!hasRealPlayerInChannel)
            {
                if(g_DebugEnabled)
                {
                    //LOG_INFO("server.loading", "[Ollama Chat] Bot {} skipped - no real players in channel '{}'", candidate->GetName(), channel->GetName());
                }
                continue;
            }
            
            // ONLY add bots that passed ALL verifications
            eligibleBots.push_back(candidate);
            if(g_DebugEnabled)
            {
                // LOG_INFO("server.loading", "[Ollama Chat] VERIFIED eligible bot {} in channel '{}' - Distance: {:.2f}, Zone match: {}", candidate->GetName(), channel->GetName(), candidate->GetDistance(player), (candidate->GetZoneId() == player->GetZoneId()));
            }
        }
        
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Found {} bots in channel instance '{}'", 
                    eligibleBots.size(), channel->GetName());
        }
    }
    else
    {
        // For other chat types (say, yell, guild, party, etc.), use all players and filter by eligibility
        auto const& allPlayers = ObjectAccessor::GetPlayers();
        for (auto const& itr : allPlayers)
        {
            Player* candidate = itr.second;
            if (candidate->IsInWorld() && candidate != player)
            {
                PlayerbotAI* candidateAI = PlayerbotsMgr::instance().GetPlayerbotAI(candidate);
                if (candidateAI && candidateAI->IsBotAI())
                {
                    // For Guild/Party, verify there's a real player in that guild/party
                    if (sourceLocal == SRC_GUILD_LOCAL || sourceLocal == SRC_OFFICER_LOCAL)
                    {
                        if (candidate->GetGuildId() != 0)
                        {
                            // Check if any real player is online in this guild
                            bool hasRealPlayerInGuild = false;
                            for (auto const& guildPlayerItr : allPlayers)
                            {
                                Player* guildMember = guildPlayerItr.second;
                                if (guildMember && guildMember->GetGuildId() == candidate->GetGuildId())
                                {
                                    PlayerbotAI* memberAI = PlayerbotsMgr::instance().GetPlayerbotAI(guildMember);
                                    if (!memberAI || !memberAI->IsBotAI())
                                    {
                                        hasRealPlayerInGuild = true;
                                        break;
                                    }
                                }
                            }
                            if (!hasRealPlayerInGuild)
                                continue; // Skip bot - no real players in guild
                        }
                    }
                    else if (sourceLocal == SRC_PARTY_LOCAL || sourceLocal == SRC_RAID_LOCAL)
                    {
                        Group* group = candidate->GetGroup();
                        if (group)
                        {
                            // Check if any real player is in this group
                            bool hasRealPlayerInGroup = false;
                            for (GroupReference* ref = group->GetFirstMember(); ref; ref = ref->next())
                            {
                                Player* member = ref->GetSource();
                                if (member)
                                {
                                    PlayerbotAI* memberAI = PlayerbotsMgr::instance().GetPlayerbotAI(member);
                                    if (!memberAI || !memberAI->IsBotAI())
                                    {
                                        hasRealPlayerInGroup = true;
                                        break;
                                    }
                                }
                            }
                            if (!hasRealPlayerInGroup)
                                continue; // Skip bot - no real players in group
                        }
                    }
                    else if (sourceLocal == SRC_SAY_LOCAL || sourceLocal == SRC_YELL_LOCAL)
                    {
                        // For Say/Yell, require a real player within hearing distance
                        float threshold = (sourceLocal == SRC_SAY_LOCAL) ? g_SayDistance : g_YellDistance;
                        bool hasRealPlayerNearby = false;
                        
                        if (candidate->IsInWorld() && threshold > 0.0f)
                        {
                            for (auto const& nearbyPlayerItr : allPlayers)
                            {
                                Player* nearbyPlayer = nearbyPlayerItr.second;
                                if (nearbyPlayer && nearbyPlayer->IsInWorld())
                                {
                                    PlayerbotAI* nearbyAI = PlayerbotsMgr::instance().GetPlayerbotAI(nearbyPlayer);
                                    if (!nearbyAI || !nearbyAI->IsBotAI())
                                    {
                                        if (candidate->GetDistance(nearbyPlayer) <= threshold)
                                        {
                                            hasRealPlayerNearby = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        
                        if (!hasRealPlayerNearby)
                            continue; // Skip bot - no real player can hear Say/Yell
                    }
                    
                    eligibleBots.push_back(candidate);
                }
            }
        }
    }
    
    std::vector<Player*> candidateBots;
    int notEligibleCount = 0;
    for (Player* bot : eligibleBots)
    {
        if (!bot)
        {
            continue;
        }
        
        // For channel messages, bots in eligibleBots have already passed STRICT channel checks
        // Only run additional eligibility checks for non-channel sources
        // EXCEPTION: If channel is nullptr but sourceLocal is a channel type (like GENERAL), 
        // treat it as a channel message (happens with bot-initiated messages)
        bool isChannelSource = (sourceLocal == SRC_GENERAL_LOCAL);
        
        if (channel != nullptr || isChannelSource)
        {
            // Channel bots have already been verified to be in EXACT same channel instance
            // OR this is a channel-type source (General) even without channel object
            candidateBots.push_back(bot);
        }
        else
        {
            // For non-channel sources (Say/Yell/Guild/Party/Whisper), run the full eligibility check
            if (IsBotEligibleForChatChannelLocal(bot, player, sourceLocal, channel, receiver))
                candidateBots.push_back(bot);
            else
                notEligibleCount++;
        }
    }
    
    if (g_DebugEnabled && notEligibleCount > 0)
    {
        LOG_INFO("server.loading", "[Ollama Chat] {} bots not eligible for {} (distance/guild/party checks failed)", 
                notEligibleCount, ChatChannelSourceLocalStr[sourceLocal]);
    }
    
    // Determine reply chance based on channel type
    uint32_t chance;
    if (sourceLocal == SRC_SAY_LOCAL || sourceLocal == SRC_YELL_LOCAL)
    {
        // Say/Yell channel type
        chance = senderIsBot ? g_BotReplyChance_Say : g_PlayerReplyChance_Say;
    }
    else if (sourceLocal == SRC_PARTY_LOCAL || sourceLocal == SRC_RAID_LOCAL)
    {
        // Party/Raid channel type
        chance = senderIsBot ? g_BotReplyChance_Party : g_PlayerReplyChance_Party;
    }
    else if (sourceLocal == SRC_GUILD_LOCAL || sourceLocal == SRC_OFFICER_LOCAL)
    {
        // Guild/Officer channel type
        chance = senderIsBot ? g_BotReplyChance_Guild : g_PlayerReplyChance_Guild;
    }
    else if (sourceLocal == SRC_GENERAL_LOCAL)
    {
        // General/Trade/Custom channel type
        chance = senderIsBot ? g_BotReplyChance_Channel : g_PlayerReplyChance_Channel;
    }
    else
    {
        // Default fallback (whispers, etc.) - use Say chances
        chance = senderIsBot ? g_BotReplyChance_Say : g_PlayerReplyChance_Say;
    }
    
    if(g_DebugEnabled)
    {
        LOG_INFO("server.loading", "[Ollama Chat] Sender: {} ({}), Channel: {}, Reply Chance: {}%, Candidate Bots: {}",
                player->GetName(), senderIsBot ? "BOT" : "PLAYER", ChatChannelSourceLocalStr[sourceLocal], chance, candidateBots.size());
    }
    
    std::vector<Player*> finalCandidates;
    
    // For whispers, handle directly - there should only be one receiver bot
    if (sourceLocal == SRC_WHISPER_LOCAL)
    {
        if (!candidateBots.empty())
        {
            Player* whisperBot = candidateBots[0]; // Should only be one bot for whispers
            if (!(g_DisableRepliesInCombat && whisperBot->IsInCombat()))
            {
                finalCandidates.push_back(whisperBot);
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Whisper: Bot {} selected to respond", whisperBot->GetName());
                }
            }
        }
    }
    else
    {
        // Handle non-whisper chats with normal multi-bot logic
        std::vector<std::pair<size_t, Player*>> mentionedBots;

        // Helper to convert string to lowercase safely
        auto toLowerStr = [](const std::string& str) -> std::string {
            std::string result = str;
            for (char& c : result)
            {
                c = std::tolower(static_cast<unsigned char>(c));
            }
            return result;
        };

        // Helper to check if a bot name is mentioned as a complete word
        auto isBotNameMentioned = [&trimmedMsg, &toLowerStr](const std::string& botName) -> size_t {
            std::string lowerMsg = toLowerStr(trimmedMsg);
            std::string lowerBotName = toLowerStr(botName);
            
            size_t pos = 0;
            while ((pos = lowerMsg.find(lowerBotName, pos)) != std::string::npos)
            {
                // Check if it's a word boundary before the name
                bool validStart = (pos == 0 || !std::isalnum(static_cast<unsigned char>(lowerMsg[pos - 1])));
                // Check if it's a word boundary after the name
                size_t endPos = pos + lowerBotName.length();
                bool validEnd = (endPos >= lowerMsg.length() || !std::isalnum(static_cast<unsigned char>(lowerMsg[endPos])));
                
                if (validStart && validEnd)
                {
                    return pos; // Found a valid word-boundary match
                }
                pos++; // Continue searching
            }
            return std::string::npos;
        };

        for (Player* bot : candidateBots)
        {
            if (!bot)
            {
                continue;
            }
            if (g_DisableRepliesInCombat && bot->IsInCombat())
            {
                continue;
            }
            
            size_t pos = isBotNameMentioned(bot->GetName());
            if (pos != std::string::npos)
            {
                mentionedBots.emplace_back(pos, bot);
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} mentioned at position {} in message", bot->GetName(), pos);
                }
            }
        }

        if (!mentionedBots.empty())
        {
            // Sort by position to get the first mentioned bot
            std::sort(mentionedBots.begin(), mentionedBots.end(),
                      [](const std::pair<size_t, Player*> &a, const std::pair<size_t, Player*> &b) { return a.first < b.first; });
            Player* chosen = mentionedBots.front().second;
            if (!(g_DisableRepliesInCombat && chosen->IsInCombat()))
            {
                finalCandidates.push_back(chosen);
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} selected (mentioned first at position {})", 
                            chosen->GetName(), mentionedBots.front().first);
                }
            }
        }
        else
        {
            for (Player* bot : candidateBots)
            {
                if (g_DisableRepliesInCombat && bot->IsInCombat())
                {
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} skipped - in combat", bot->GetName());
                    }
                    continue;
                }
                uint32_t roll = urand(0, 99);
                if (roll < chance)
                {
                    finalCandidates.push_back(bot);
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} PASSED chance roll ({} < {}%)", bot->GetName(), roll, chance);
                    }
                }
                else if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} FAILED chance roll ({} >= {}%)", bot->GetName(), roll, chance);
                }
            }
        }
    }

    
    if (finalCandidates.empty())
    {
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] *** NO BOTS RESPONDING *** to {} from {} in {} channel. "
                    "Eligible: {}, Candidates: {}, Final: 0, Chance: {}%",
                    senderIsBot ? "BOT" : "PLAYER", player->GetName(), ChatChannelSourceLocalStr[sourceLocal],
                    eligibleBots.size(), candidateBots.size(), chance);
            LOG_INFO("server.loading", "[Ollama Chat] No eligible bots found to respond to message '{}'. "
                    "Source: {}, Eligible bots: {}, Candidate bots: {}, Combat disabled: {}",
                    msg, ChatChannelSourceLocalStr[sourceLocal], eligibleBots.size(), 
                    candidateBots.size(), g_DisableRepliesInCombat);
        }
        return;
    }
    
    if (finalCandidates.size() > g_MaxBotsToPick)
    {
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(finalCandidates.begin(), finalCandidates.end(), g);
        uint32_t countToPick = urand(1, g_MaxBotsToPick);
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Limiting {} bots to {} (MaxBotsToPick)", finalCandidates.size(), countToPick);
        }
        finalCandidates.resize(countToPick);
    }
    
    if(g_DebugEnabled && !finalCandidates.empty())
    {
        std::string botNames;
        for (Player* bot : finalCandidates)
        {
            if (!botNames.empty()) botNames += ", ";
            botNames += bot->GetName();
        }
        LOG_INFO("server.loading", "[Ollama Chat] *** {} BOTS RESPONDING *** to {} from {} in {}: [{}]",
                finalCandidates.size(), senderIsBot ? "BOT" : "PLAYER", player->GetName(),
                ChatChannelSourceLocalStr[sourceLocal], botNames);
    }
    
    uint64_t senderGuid = player->GetGUID().GetRawValue();
    
    for (Player* bot : finalCandidates)
    {
        float distance = player->GetDistance(bot);
        if(g_DebugEnabled)
        {
            LOG_INFO("server.loading", "[Ollama Chat] Bot {} (distance: {}) is set to respond.", bot->GetName(), distance);
        }
        if (bot == nullptr) {
            continue;
        }

        std::string prompt = GenerateBotPrompt(bot, msg, player);
        uint64_t botGuid = bot->GetGUID().GetRawValue();
        
        std::thread([botGuid, senderGuid, prompt, sourceLocal, channelId = (channel ? channel->GetChannelId() : 0), channelName = (channel ? channel->GetName() : ""), msg]() {
            // Channel-aware human reaction delay before stopping to face the speaker and type
            int reactionMs = (sourceLocal == SRC_WHISPER_LOCAL || sourceLocal == SRC_PARTY_LOCAL) ? 1300 : 2800;
            std::this_thread::sleep_for(std::chrono::milliseconds(reactionMs));
            Player* bPtr = ObjectAccessor::FindPlayer(ObjectGuid(botGuid));
            Player* pPtr = ObjectAccessor::FindPlayer(ObjectGuid(senderGuid));
            if (bPtr && pPtr && !bPtr->IsInCombat())
            {
                bPtr->GetMotionMaster()->Clear();
                bPtr->GetMotionMaster()->MoveIdle();
                bPtr->SetFacingToObject(pPtr);
                RefreshConversation(bPtr, pPtr); // begin 40s attention window
            }
            try {
                // Use the QueryManager to submit the query.
                auto responseFuture = SubmitQuery(prompt);
                if (!responseFuture.valid())
                {
                    return;
                }
                std::string response = responseFuture.get();
                
                std::vector<std::string> commands;
                std::vector<std::string> emotes;
                
                // Repeatedly parse [CMD: <cmd>], CMD: <cmd>, [EMOTE: <emote>], EMOTE: <emote> case-insensitively
                while (true)
                {
                    // Trim leading whitespace
                    size_t startSpace = response.find_first_not_of(" \t\r\n");
                    if (startSpace != std::string::npos)
                        response = response.substr(startSpace);
                    else
                    {
                        response = "";
                        break;
                    }
                        
                    if (StartsWithIgnoreCase(response, "[cmd:"))
                    {
                        size_t cmdEnd = response.find("]");
                        if (cmdEnd != std::string::npos)
                        {
                            size_t colonPos = response.find(":");
                            std::string cmd = response.substr(colonPos + 1, cmdEnd - (colonPos + 1));
                            // trim spaces
                            size_t s = cmd.find_first_not_of(" \t");
                            size_t e = cmd.find_last_not_of(" \t");
                            if (s != std::string::npos && e != std::string::npos)
                                cmd = cmd.substr(s, e - s + 1);
                            if (!cmd.empty())
                                commands.push_back(cmd);
                            response = response.substr(cmdEnd + 1);
                            continue;
                        }
                    }
                    else if (StartsWithIgnoreCase(response, "cmd:"))
                    {
                        size_t start = response.find_first_not_of(" \t", 4);
                        if (start != std::string::npos)
                        {
                            size_t end = response.find_first_of(" \t\r\n,.;[]()", start);
                            std::string cmd;
                            if (end != std::string::npos)
                            {
                                cmd = response.substr(start, end - start);
                                response = response.substr(end);
                            }
                            else
                            {
                                cmd = response.substr(start);
                                response = "";
                            }
                            if (!cmd.empty())
                                commands.push_back(cmd);
                            continue;
                        }
                    }
                    else if (StartsWithIgnoreCase(response, "[emote:"))
                    {
                        size_t emoteEnd = response.find("]");
                        if (emoteEnd != std::string::npos)
                        {
                            size_t colonPos = response.find(":");
                            std::string emoteName = response.substr(colonPos + 1, emoteEnd - (colonPos + 1));
                            // trim spaces
                            size_t s = emoteName.find_first_not_of(" \t");
                            size_t e = emoteName.find_last_not_of(" \t");
                            if (s != std::string::npos && e != std::string::npos)
                                emoteName = emoteName.substr(s, e - s + 1);
                            if (!emoteName.empty())
                                emotes.push_back(emoteName);
                            response = response.substr(emoteEnd + 1);
                            continue;
                        }
                    }
                    else if (StartsWithIgnoreCase(response, "[action:"))
                    {
                        // Handle LLM-invented hybrid tags: [ACTION:EMOTE:dance] or [ACTION:CMD:trade]
                        size_t actionEnd = response.find("]");
                        if (actionEnd != std::string::npos)
                        {
                            // Inner content between '[action:' (8 chars) and ']'
                            std::string inner = response.substr(8, actionEnd - 8);
                            // trim
                            size_t s = inner.find_first_not_of(" \t");
                            if (s != std::string::npos) inner = inner.substr(s);
                            response = response.substr(actionEnd + 1);
                            if (StartsWithIgnoreCase(inner, "emote:"))
                            {
                                std::string emoteName = inner.substr(6);
                                size_t es = emoteName.find_first_not_of(" \t");
                                size_t ee = emoteName.find_last_not_of(" \t");
                                if (es != std::string::npos && ee != std::string::npos)
                                    emoteName = emoteName.substr(es, ee - es + 1);
                                if (!emoteName.empty())
                                    emotes.push_back(emoteName);
                            }
                            else if (StartsWithIgnoreCase(inner, "cmd:"))
                            {
                                std::string cmd = inner.substr(4);
                                size_t cs = cmd.find_first_not_of(" \t");
                                size_t ce = cmd.find_last_not_of(" \t");
                                if (cs != std::string::npos && ce != std::string::npos)
                                    cmd = cmd.substr(cs, ce - cs + 1);
                                if (!cmd.empty())
                                    commands.push_back(cmd);
                            }
                            // else ignore unknown [action:X] tags silently
                            continue;
                        }
                    }
                    else if (StartsWithIgnoreCase(response, "emote:"))
                    {
                        size_t start = response.find_first_not_of(" \t", 6);
                        if (start != std::string::npos)
                        {
                            size_t end = response.find_first_of(" \t\r\n,.;[]()", start);
                            std::string emoteName;
                            if (end != std::string::npos)
                            {
                                emoteName = response.substr(start, end - start);
                                response = response.substr(end);
                            }
                            else
                            {
                                emoteName = response.substr(start);
                                response = "";
                            }
                            if (!emoteName.empty())
                                emotes.push_back(emoteName);
                            continue;
                        }
                    }
                    break;
                }
                
                // Global cleanup: strip any remaining [CMD:...], CMD:..., [EMOTE:...], EMOTE:... tags from response
                std::regex tagRegex(R"(\[?(?:CMD|EMOTE|ACTION)\s*:[^\]\r\n]+\]?\s*)", std::regex_constants::icase);
                response = std::regex_replace(response, tagRegex, "");

                // Trim leading/trailing spaces from clean response
                size_t firstNonSpace = response.find_first_not_of(" \t\r\n");
                size_t lastNonSpace = response.find_last_not_of(" \t\r\n");
                if (firstNonSpace != std::string::npos && lastNonSpace != std::string::npos)
                    response = response.substr(firstNonSpace, lastNonSpace - firstNonSpace + 1);
                else
                    response = "";

                // Reacquire pointers by GUID.
                Player* botPtr = ObjectAccessor::FindPlayer(ObjectGuid(botGuid));
                Player* senderPtr = ObjectAccessor::FindPlayer(ObjectGuid(senderGuid));
                PlayerbotAI* origSenderAI = senderPtr ? PlayerbotsMgr::instance().GetPlayerbotAI(senderPtr) : nullptr;
                bool isReplyToBot = (origSenderAI && origSenderAI->IsBotAI());
                if (!botPtr)
                {
                    if(g_DebugEnabled)
                    {
                        LOG_ERROR("server.loading", "[Ollama Chat] Failed to reacquire bot from GUID {}", botGuid);
                    }
                    return;
                }
                if (!senderPtr)
                {
                    if(g_DebugEnabled)
                    {
                        LOG_ERROR("server.loading", "[Ollama Chat] Failed to reacquire sender from GUID {}", senderGuid);
                    }
                    return;
                }
                if (response.empty() && commands.empty() && emotes.empty())
                {
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[OllamaChat] Bot {} skipped reply (empty response)", botPtr->GetName());
                    }
                    return;
                }
                PlayerbotAI* botAI = PlayerbotsMgr::instance().GetPlayerbotAI(botPtr);
                if (!botAI)
                {
                    if(g_DebugEnabled)
                    {
                        LOG_ERROR("server.loading", "[Ollama Chat] No PlayerbotAI found for bot {}", botPtr->GetName());
                    }
                    return;
                }
                
                // Simulate typing delay if enabled
                if (g_EnableTypingSimulation)
                {
                    uint32_t delay = g_TypingSimulationBaseDelay + (response.length() * g_TypingSimulationDelayPerChar);
                    if (g_DebugEnabled)
                        LOG_INFO("server.loading", "[OllamaChat] Bot {} simulating typing delay: {}ms for {} characters", 
                                 botPtr->GetName(), delay, response.length());
                    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
                    
                    // Reacquire pointers after delay
                    botPtr = ObjectAccessor::FindPlayer(ObjectGuid(botGuid));
                    if (!botPtr) return;
                    botAI = PlayerbotsMgr::instance().GetPlayerbotAI(botPtr);
                    if (!botAI) return;
                    senderPtr = ObjectAccessor::FindPlayer(ObjectGuid(senderGuid));
                    if (!senderPtr) return;
                }
                
                // Trigger parsed emotes and commands on the bot
                if (botPtr && !botPtr->IsInCombat())
                {
                    // Emotes
                    for (std::string const& emote : emotes)
                    {
                        TriggerEmote(botPtr, emote);
                    }
                    
                    // Commands
                    if (botAI && senderPtr)
                    {
                        for (std::string cmd : commands)
                        {
                            // Smart Distance Guard: If trading from >15 yards, convert to invite
                            if (cmd == "trade" && botPtr->GetDistance(senderPtr) > 15.0f)
                            {
                                cmd = "invite";
                            }
                            // Smart Invite Guard: Drop redundant invite if already grouped
                            if (cmd == "invite" && botPtr->GetGroup() && botPtr->GetGroup()->IsMember(senderPtr->GetGUID()))
                            {
                                continue;
                            }
                            // Quest name→ID resolver: if "accept <non-numeric>", resolve via DB
                            if (cmd.rfind("accept ", 0) == 0)
                            {
                                std::string arg = cmd.substr(7);
                                // trim
                                size_t s = arg.find_first_not_of(" \t");
                                if (s != std::string::npos) arg = arg.substr(s);
                                // if not purely numeric, do a DB lookup
                                bool isNumeric = !arg.empty() && arg.find_first_not_of("0123456789") == std::string::npos;
                                if (!isNumeric && !arg.empty())
                                {
                                    QueryResult qr = WorldDatabase.Query("SELECT Id FROM quest_template WHERE LogTitle LIKE \'%{}%\' LIMIT 1", arg);
                                    if (qr)
                                    {
                                        uint32 questId = (*qr)[0].Get<uint32>();
                                        cmd = "accept " + std::to_string(questId);
                                    }
                                }
                            }
                            // For trade: pass the full LLM reply as param so TradeAction can parse gold/items
                            if (cmd == "trade")
                            {
                                botAI->HandleCommand(CHAT_MSG_WHISPER, "trade " + response, senderPtr);
                            }
                            // [CMD: lfg] — queue bot for dungeon via playerbots LFG action
                            else if (cmd == "lfg")
                            {
                                botAI->HandleCommand(CHAT_MSG_WHISPER, "lfg", senderPtr);
                            }
                            else if (cmd == "duel")
                            {
                                botAI->HandleCommand(CHAT_MSG_WHISPER, "duel", senderPtr);
                            }
                            else
                            {
                                botAI->HandleCommand(CHAT_MSG_WHISPER, cmd, senderPtr);
                            }
                        }
                    }
                }

                // Refresh attention after bot reply; expire on farewell keywords
                if (botPtr && senderPtr)
                {
                    static const std::vector<std::string> farewells = {"bye","cya","see ya","gtg","gn","ttyl","later","farewell","good luck"};
                    bool isFarewell = false;
                    std::string lowerMsg = msg;
                    std::transform(lowerMsg.begin(), lowerMsg.end(), lowerMsg.begin(), ::tolower);
                    for (auto const& fw : farewells)
                    {
                        size_t pos = lowerMsg.find(fw);
                        while (pos != std::string::npos)
                        {
                            bool startOk = (pos == 0 || !std::isalnum((unsigned char)lowerMsg[pos - 1]));
                            bool endOk   = (pos + fw.size() >= lowerMsg.size() || !std::isalnum((unsigned char)lowerMsg[pos + fw.size()]));
                            if (startOk && endOk) { isFarewell = true; break; }
                            pos = lowerMsg.find(fw, pos + 1);
                        }
                        if (isFarewell) break;
                    }

                    if (isFarewell)
                    {
                        RefreshConversation(botPtr, senderPtr, 3);  // 3s then wave goodbye
                        // Proactively fire the farewell emote after 3s in a detached thread
                        uint64_t farewellBotGuid = botPtr->GetGUID().GetRawValue();
                        std::thread([farewellBotGuid]()
                        {
                            std::this_thread::sleep_for(std::chrono::seconds(3));
                            Player* fareBot = ObjectAccessor::FindPlayer(ObjectGuid(farewellBotGuid));
                            if (fareBot)
                                ExpireConversation(fareBot, true);
                        }).detach();
                    }
                    else
                    {
                        // Dynamic attention window: sentiment-based tiers + random jitter
                        // so bots that like you more stay engaged much longer, and it never
                        // feels like a fixed timer.
                        float sentiment = GetBotPlayerSentiment(
                            botPtr->GetGUID().GetRawValue(),
                            senderPtr->GetGUID().GetRawValue());

                        int dynDuration;
                        if (sentiment < 0.3f)
                        {
                            // Cold — drifts away soon: 30–75s
                            dynDuration = 30 + (int)urand(0, 45);
                        }
                        else if (sentiment < 0.7f)
                        {
                            // Neutral — casual interest: 75–180s
                            dynDuration = 75 + (int)urand(0, 105);
                        }
                        else
                        {
                            // Warm — really engaged: 150–300s
                            dynDuration = 150 + (int)urand(0, 150);
                        }

                        if (g_DebugEnabled)
                            LOG_INFO("server.loading", "[OllamaChat] Bot {} attention window: {}s (sentiment={:.2f})",
                                     botPtr->GetName(), dynDuration, sentiment);

                        RefreshConversation(botPtr, senderPtr, dynDuration);
                        TickIdleEmote(botPtr);  // fidget if attention window active
                    }
                }

                // Route the response.
                if (!response.empty())
                {
                if (channelId != 0 && !channelName.empty())
                {
                    // For channels, get the channel instance for the bot's team
                    ChannelMgr* cMgr = ChannelMgr::forTeam(botPtr->GetTeamId());
                    if (cMgr)
                    {
                        Channel* targetChannel = cMgr->GetChannel(channelName, botPtr);
                        if (targetChannel)
                        {
                            if(g_DebugEnabled)
                            {
                                LOG_INFO("server.loading", "[Ollama Chat] Bot {} found channel '{}' (ID: {}), checking membership...", 
                                        botPtr->GetName(), channelName, targetChannel->GetChannelId());
                            }
                            
                            if (botPtr->IsInChannel(targetChannel))
                            {
                                if(g_DebugEnabled)
                                {
                                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} is confirmed in channel '{}', sending message...", 
                                            botPtr->GetName(), channelName);
                                }
                                targetChannel->Say(botPtr->GetGUID(), response, LANG_UNIVERSAL);
                                ProcessBotChatMessage(botPtr, response, SRC_GENERAL_LOCAL, targetChannel, isReplyToBot);
                                if(g_DebugEnabled)
                                {
                                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} responded in channel {}: {}", 
                                            botPtr->GetName(), channelName, response);
                                }
                            }
                            else
                            {
                                if(g_DebugEnabled)
                                {
                                    LOG_ERROR("server.loading", "[Ollama Chat] Bot {} NOT in channel '{}' according to IsInChannel check - skipping reply", 
                                                botPtr->GetName(), channelName);
                                }
                                // Don't fallback to Say - if bot isn't in the channel, don't reply at all
                            }
                        }
                        else
                        {
                            if(g_DebugEnabled)
                            {
                                LOG_ERROR("server.loading", "[Ollama Chat] Bot {} cannot find channel '{}' (ID: {}) for team {} - skipping reply", 
                                         botPtr->GetName(), channelName, channelId, (int)botPtr->GetTeamId());
                            }
                            // Don't fallback to Say - if channel doesn't exist, don't reply at all
                        }
                    }
                }
                else
                {
                    switch (sourceLocal)
                    {
                        case SRC_GUILD_LOCAL: 
                            botAI->SayToGuild(response);
                            ProcessBotChatMessage(botPtr, response, SRC_GUILD_LOCAL, nullptr, isReplyToBot);
                            break;
                        case SRC_OFFICER_LOCAL: 
                            botAI->SayToGuild(response);
                            ProcessBotChatMessage(botPtr, response, SRC_OFFICER_LOCAL, nullptr, isReplyToBot);
                            break;
                        case SRC_PARTY_LOCAL: 
                            botAI->SayToParty(response);
                            ProcessBotChatMessage(botPtr, response, SRC_PARTY_LOCAL, nullptr, isReplyToBot);
                            break;
                        case SRC_RAID_LOCAL:  
                            botAI->SayToRaid(response);
                            ProcessBotChatMessage(botPtr, response, SRC_RAID_LOCAL, nullptr, isReplyToBot);
                            break;
                        case SRC_SAY_LOCAL:
                            // Only send Say if someone (real player or bot) is within say distance
                            {
                                bool someoneCanHear = false;
                                if (botPtr->IsInWorld())
                                {
                                    for (auto const& pair : ObjectAccessor::GetPlayers())
                                    {
                                        Player* nearbyPlayer = pair.second;
                                        if (!nearbyPlayer || nearbyPlayer == botPtr || !nearbyPlayer->IsInWorld())
                                            continue;
                                        // Only count real players, not other bots
                                        PlayerbotAI* nearAI = PlayerbotsMgr::instance().GetPlayerbotAI(nearbyPlayer);
                                        if (nearAI && nearAI->IsBotAI())
                                            continue;
                                        if (botPtr->GetDistance(nearbyPlayer) <= g_SayDistance)
                                        {
                                            someoneCanHear = true;
                                            break;
                                        }
                                    }
                                }
                                
                                if (someoneCanHear)
                                {
                                    botAI->Say(response);
                                    ProcessBotChatMessage(botPtr, response, SRC_SAY_LOCAL, nullptr, isReplyToBot);
                                }
                                else if (g_DebugEnabled)
                                {
                                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} skipping Say reply - no one within {} yards to hear it", 
                                            botPtr->GetName(), g_SayDistance);
                                }
                            }
                            break;
                        case SRC_YELL_LOCAL:
                            // Only send Yell if someone is within yell distance
                            {
                                bool someoneCanHear = false;
                                if (botPtr->IsInWorld())
                                {
                                    for (auto const& pair : ObjectAccessor::GetPlayers())
                                    {
                                        Player* nearbyPlayer = pair.second;
                                        if (nearbyPlayer && nearbyPlayer != botPtr && nearbyPlayer->IsInWorld())
                                        {
                                            if (botPtr->GetDistance(nearbyPlayer) <= g_YellDistance)
                                            {
                                                someoneCanHear = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                
                                if (someoneCanHear)
                                {
                                    botAI->Yell(response);
                                    ProcessBotChatMessage(botPtr, response, SRC_YELL_LOCAL, nullptr, isReplyToBot);
                                }
                                else if (g_DebugEnabled)
                                {
                                    LOG_INFO("server.loading", "[Ollama Chat] Bot {} skipping Yell reply - no one within {} yards to hear it", 
                                            botPtr->GetName(), g_YellDistance);
                                }
                            }
                            break;
                        case SRC_WHISPER_LOCAL:
                            // For whispers, find the original sender and whisper back
                            {
                                Player* originalSender = ObjectAccessor::FindPlayer(ObjectGuid(senderGuid));
                                if (originalSender)
                                {
                                    if(g_DebugEnabled)
                                    {
                                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} whispering response '{}' to {}", 
                                                botPtr->GetName(), response, originalSender->GetName());
                                    }
                                    botAI->Whisper(response, originalSender->GetName());
                                    // Don't trigger ProcessBotChatMessage for whispers - they're private
                                }
                                else if(g_DebugEnabled)
                                {
                                    LOG_ERROR("server.loading", "[Ollama Chat] Cannot whisper response - original sender not found for GUID {}", senderGuid);
                                }
                            }
                            break;
                        default:              
                            botAI->Say(response);
                            ProcessBotChatMessage(botPtr, response, SRC_SAY_LOCAL, nullptr, isReplyToBot);
                            break;
                    }
                }
                }
                
                // Update sentiment based on the player's message
                UpdateBotPlayerSentiment(botPtr, senderPtr, msg);
                
                AppendBotConversation(botGuid, senderGuid, msg, response);
                if (botPtr->IsInWorld() && senderPtr->IsInWorld())
                {
                    float respDistance = senderPtr->GetDistance(botPtr);
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} (distance: {}) responded: {}", botPtr->GetName(), respDistance, response);
                    }
                }
                else
                {
                    if(g_DebugEnabled)
                    {
                        LOG_INFO("server.loading", "[Ollama Chat] Bot {} responded: {} (distance not calculated - players not in world)", botPtr->GetName(), response);
                    }
                }
            }
            catch (const std::exception& ex)
            {
                if(g_DebugEnabled)
                {
                    LOG_ERROR("server.loading", "[Ollama Chat] Exception in bot response thread: {}", ex.what());
                }
            }
        }).detach();
    }
}



static bool IsBotEligibleForChatChannelLocal(Player* bot, Player* player, ChatChannelSourceLocal source, Channel* channel, Player* receiver)
{
    if (!bot || !player || bot == player)
    {
        if (g_DebugEnabled)
            LOG_INFO("server.loading", "[Ollama Chat] IsBotEligible: FAILED basic check - bot={}, player={}, same={}", 
                    (void*)bot, (void*)player, (bot == player));
        return false;
    }
    if (!PlayerbotsMgr::instance().GetPlayerbotAI(bot))
    {
        if (g_DebugEnabled)
            LOG_INFO("server.loading", "[Ollama Chat] IsBotEligible: Bot {} FAILED - no PlayerbotAI", bot->GetName());
        return false;
    }
        
    // For whispers, only the specific receiver should respond
    if (source == SRC_WHISPER_LOCAL)
    {
        // Don't allow bot-to-bot whisper responses
        PlayerbotAI* senderAI = PlayerbotsMgr::instance().GetPlayerbotAI(player);
        if (senderAI && senderAI->IsBotAI())
        {
            return false;
        }
        
        return (receiver && bot == receiver);
    }
    
    // Check team compatibility for non-proximity chats (except channels which can be cross-faction)
    // Say and Yell are proximity-based and don't require same faction
    bool isProximityChatSource = (source == SRC_SAY_LOCAL || source == SRC_YELL_LOCAL);
    if (!channel && !isProximityChatSource && bot->GetTeamId() != player->GetTeamId())
        return false;
    
    // For channels, check if bot is in the specific channel instance
    if (channel)
    {
        // Verify the channel is valid before proceeding
        if (!channel)
        {
            if(g_DebugEnabled)
            {
                LOG_ERROR("server.loading", "[Ollama Chat] IsBotEligibleForChatChannelLocal: Channel is null");
            }
            return false;
        }
            
        // ONLY use exact channel instance check - NO Player::IsInChannel() anymore
        ChannelMgr* candidateCMgr = ChannelMgr::forTeam(bot->GetTeamId());
        if (!candidateCMgr)
            return false;
            
        Channel* candidateChannel = candidateCMgr->GetChannel(channel->GetName(), bot);
        // Verify both channels are valid and are the exact same instance
        if (!candidateChannel || candidateChannel != channel)
        {
            if(g_DebugEnabled)
            {
                LOG_INFO("server.loading", "[Ollama Chat] IsBotEligibleForChatChannelLocal: Bot {} not in same channel instance '{}' - Bot team: {}, Channel ptr: {} vs {}", 
                        bot->GetName(), channel->GetName(), (int)bot->GetTeamId(),
                        (void*)candidateChannel, (void*)channel);
            }
            return false;
        }
        
        // Additional team check for cross-faction channels - only allow same faction unless it's a global channel
        if (bot->GetTeamId() != player->GetTeamId())
        {
            // Allow cross-faction only for specific global channels
            bool isGlobalChannel = (channel->GetName().find("World") != std::string::npos || 
                                   channel->GetName().find("LookingForGroup") != std::string::npos);
            if (!isGlobalChannel)
            {
                if(g_DebugEnabled)
                {
                    LOG_INFO("server.loading", "[Ollama Chat] IsBotEligibleForChatChannelLocal: Bot {} different faction from player - Bot: {}, Player: {}, Channel: '{}'", bot->GetName(), (int)bot->GetTeamId(), (int)player->GetTeamId(), channel->GetName());
                }
                return false;
            }
        }
    }
    
    bool isInParty = (player->GetGroup() && bot->GetGroup() && (player->GetGroup() == bot->GetGroup()));
    float threshold = 0.0f;
    
    switch (source)
    {
        case SRC_SAY_LOCAL:    
            threshold = g_SayDistance;
            if (threshold > 0.0f)
            {
                if (!bot->IsInWorld() || !player->IsInWorld())
                    return false;
                    
                float distance = bot->GetDistance(player);
                return distance <= threshold;
            }
            return false;
            
        case SRC_YELL_LOCAL:   
            threshold = g_YellDistance;
            return (threshold > 0.0f && player->GetDistance(bot) <= threshold);
            
        case SRC_GUILD_LOCAL:
        case SRC_OFFICER_LOCAL:
            return (player->GetGuild() && bot->GetGuildId() == player->GetGuildId());
            
        case SRC_PARTY_LOCAL:
        case SRC_RAID_LOCAL:
            return isInParty;
            
        case SRC_WHISPER_LOCAL:
            // For whispers, the bot should only respond if it's the specific receiver
            return (receiver && bot == receiver);
            
        case SRC_GENERAL_LOCAL:
            // For channels like General, Trade, etc., no distance check - only channel membership matters
            // Channel membership was already checked above
            return true;
            
        default:
            return false;
    }
}


std::string GenerateBotPrompt(Player* bot, std::string playerMessage, Player* player)
{  
    if (!bot || !player) {
        return "";
    }
    PlayerbotAI* botAI = PlayerbotsMgr::instance().GetPlayerbotAI(bot);
    if (botAI == nullptr) {
        return "";
    }
    ChatHelper* helper = botAI->GetChatHelper();
    if (helper == nullptr) {
        return "";
    }
    if (g_ChatPromptTemplate.empty()) {
        LOG_ERROR("server.loading", "[Ollama Chat] GenerateBotPrompt: template is empty");
        return "";
    }

    AreaTableEntry const* botCurrentArea = botAI->GetCurrentArea();
    AreaTableEntry const* botCurrentZone = botAI->GetCurrentZone();

    uint64_t botGuid                = bot->GetGUID().GetRawValue();
    uint64_t playerGuid             = player->GetGUID().GetRawValue();

    std::string personality         = GetBotPersonality(bot);
    std::string personalityPrompt   = GetPersonalityPromptAddition(personality);
    std::string botName             = bot->GetName();
    uint32_t botLevel               = bot->GetLevel();
    uint8_t botGenderByte           = bot->getGender();
    std::string botAreaName         = botCurrentArea ? botAI->GetLocalizedAreaName(botCurrentArea): "UnknownArea";
    std::string botZoneName         = botCurrentZone ? botAI->GetLocalizedAreaName(botCurrentZone): "UnknownZone";
    std::string botMapName          = bot->GetMap() ? bot->GetMap()->GetMapName() : "UnknownMap";
    std::string botClass            = botAI->GetChatHelper()->FormatClass(bot->getClass());
    std::string botRace             = botAI->GetChatHelper()->FormatRace(bot->getRace());
    std::string botRole             = ChatHelper::FormatClass(bot, AiFactory::GetPlayerSpecTab(bot));
    std::string botGender           = (botGenderByte == 0 ? "Male" : "Female");
    std::string botFaction          = (bot->GetTeamId() == TEAM_ALLIANCE ? "Alliance" : "Horde");
    std::string botGuild            = (bot->GetGuild() ? bot->GetGuild()->GetName() : "No Guild");
    std::string botGroupStatus      = (bot->GetGroup() ? "In a group" : "Solo");
    uint32_t botGold                = bot->GetMoney() / 10000;

    std::string playerName          = player->GetName();
    uint32_t playerLevel            = player->GetLevel();
    std::string playerClass         = botAI->GetChatHelper()->FormatClass(player->getClass());
    std::string playerRace          = botAI->GetChatHelper()->FormatRace(player->getRace());
    std::string playerRole          = ChatHelper::FormatClass(player, AiFactory::GetPlayerSpecTab(player));
    uint8_t playerGenderByte        = player->getGender();
    std::string playerGender        = (playerGenderByte == 0 ? "Male" : "Female");
    std::string playerFaction       = (player->GetTeamId() == TEAM_ALLIANCE ? "Alliance" : "Horde");
    std::string playerGuild         = (player->GetGuild() ? player->GetGuild()->GetName() : "No Guild");
    std::string playerGroupStatus   = (player->GetGroup() ? "In a group" : "Solo");
    uint32_t playerGold             = player->GetMoney() / 10000;
    float playerDistance            = player->IsInWorld() && bot->IsInWorld() ? player->GetDistance(bot) : -1.0f;

    std::string chatHistory         = GetBotHistoryPrompt(botGuid, playerGuid, playerMessage);
    std::string sentimentInfo       = GetSentimentPromptAddition(bot, player);

    // Retrieve RAG information if enabled
    std::string ragInfo;
    if (g_EnableRAG && g_RAGSystem) {
        auto ragResults = g_RAGSystem->RetrieveRelevantInfo(playerMessage, g_RAGMaxRetrievedItems, g_RAGSimilarityThreshold);
        std::string ragContent = g_RAGSystem->GetFormattedRAGInfo(ragResults);
        if (!ragContent.empty()) {
            ragInfo = SafeFormat(g_RAGPromptTemplate, fmt::arg("rag_info", ragContent));
        }
        if (g_DebugEnabled) {
            LOG_INFO("server.loading", "[Ollama Chat] RAG Debug - Enabled: {}, System: {}, Message: '{}', Results: {}, Content length: {}",
                g_EnableRAG, (void*)g_RAGSystem, playerMessage, ragResults.size(), ragContent.length());
        }
    } else if (g_DebugEnabled) {
        LOG_INFO("server.loading", "[Ollama Chat] RAG Debug - Not enabled or no system - Enabled: {}, System: {}",
            g_EnableRAG, (void*)g_RAGSystem);
    }

    std::string extraInfo = SafeFormat(
        g_ChatExtraInfoTemplate,
        fmt::arg("bot_race", botRace),
        fmt::arg("bot_gender", botGender),
        fmt::arg("bot_role", botRole),
        fmt::arg("bot_faction", botFaction),
        fmt::arg("bot_guild", botGuild),
        fmt::arg("bot_group_status", botGroupStatus),
        fmt::arg("bot_gold", botGold),
        fmt::arg("player_race", playerRace),
        fmt::arg("player_gender", playerGender),
        fmt::arg("player_role", playerRole),
        fmt::arg("player_faction", playerFaction),
        fmt::arg("player_guild", playerGuild),
        fmt::arg("player_group_status", playerGroupStatus),
        fmt::arg("player_gold", playerGold),
        fmt::arg("player_distance", playerDistance),
        fmt::arg("bot_area", botAreaName),
        fmt::arg("bot_zone", botZoneName),
        fmt::arg("bot_map", botMapName)
    );
    
    std::string prompt = SafeFormat(
        g_ChatPromptTemplate,
        fmt::arg("bot_name", botName),
        fmt::arg("bot_level", botLevel),
        fmt::arg("bot_class", botClass),
        fmt::arg("bot_personality", personalityPrompt),
        fmt::arg("bot_personality_name", personality),
        fmt::arg("player_level", playerLevel),
        fmt::arg("player_class", playerClass),
        fmt::arg("player_name", playerName),
        fmt::arg("player_message", playerMessage),
        fmt::arg("extra_info", extraInfo),
        fmt::arg("chat_history", chatHistory),
        fmt::arg("sentiment_info", sentimentInfo)
    );

    // Add RAG information to the prompt if available
    if (!ragInfo.empty()) {
        prompt += ragInfo + "\n";
    }

    if (g_EnableChatBotSnapshotTemplate && IsQuestOrTaskQuery(playerMessage))
    {
        prompt += GenerateBotGameStateSnapshot(bot, player);
    }
    prompt += "\nRULES: Always reply with spoken words (under 12 words). Only add a bracketed tag when the context clearly calls for it — do NOT use commands just because the condition is met. Use [CMD:invite] ONLY if the player is asking to group up, play together, or you share a quest (see SHARED QUESTS). Use [CMD:trade] ONLY if the player asks to trade or share items, and Distance<=15. Use [CMD:follow] ONLY if asked to come over, come along, or follow. Use [CMD:duel] ONLY if challenged to a duel or fight. Use [CMD:lfg] ONLY if dungeon/group content is discussed. Use [EMOTE:x] for natural body language. NEVER output a tag without spoken words first. NEVER output raw unbracketed words like 'invite' or 'trade'. Match reply to incoming channel.\n";

    // Debug logging for full prompt including RAG information
    if (g_DebugEnabled && g_DebugShowFullPrompt) {
        LOG_INFO("server.loading", "[Ollama Chat] Full prompt sent to bot {} for player {}: {}", botName, playerName, prompt);
    }

    return prompt;
}
