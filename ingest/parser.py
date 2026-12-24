"""Parse NHL play-by-play JSON into DB-ready rows.

Event schema (observed in api-web.nhle.com/v1/gamecenter/{id}/play-by-play):

Top-level keys we use:
  id                 -> int game id
  season             -> int YYYYYYYY
  gameType           -> int (2=reg, 3=playoff)
  gameDate           -> 'YYYY-MM-DD'
  venue.default      -> str
  homeTeam.{id, abbrev, score}
  awayTeam.{id, abbrev, score}
  gameState          -> 'FINAL' | 'OFF' | 'LIVE' | 'FUT' | ...
  plays[]            -> list of event dicts

Each play:
  eventId            -> int, unique per game
  sortOrder          -> int, monotonic
  periodDescriptor.{number, periodType}
  timeInPeriod       -> 'MM:SS' elapsed
  timeRemaining      -> 'MM:SS'
  situationCode      -> 4-char string, e.g. '1551'
                        chars[0]=away goalie, chars[1]=away skaters,
                        chars[2]=home skaters, chars[3]=home goalie
                        (verified against known games; NHL doc is thin)
  typeDescKey        -> 'shot-on-goal' | 'goal' | 'missed-shot' | 'blocked-shot'
                        | 'faceoff' | 'hit' | 'giveaway' | 'takeaway' | 'penalty' | ...
  details            -> dict with event-specific fields:
    xCoord, yCoord   -> -100..100 x, -42.5..42.5 y (origin = center ice)
    eventOwnerTeamId -> team credited with event
    shootingPlayerId -> int (on shots)
    scoringPlayerId  -> int (on goals)
    goalieInNetId    -> int or missing (empty net)
    shotType         -> 'wrist' | 'snap' | 'slap' | 'backhand' | 'tip-in' | 'deflected' | 'wrap-around'
    zoneCode         -> 'O' | 'N' | 'D' (from shooter's perspective)
    homeScore, awayScore (state after the event — we adjust for 'before' on goals)

Players on a play: any key in `details` ending in "PlayerId" is a player, and the rest of
the key is their role (hittingPlayerId -> "hitting", drawnByPlayerId -> "drawn_by"). There's
no fixed list of keys on purpose: if the NHL renames one, a fixed list would go blank without
an error, and this shows the new name instead.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

# --- constants ---
SHOT_EVENTS = {"shot-on-goal", "goal", "missed-shot", "blocked-shot"}
SOG_EVENTS = {"shot-on-goal", "goal"}
CONTEXT_EVENTS = {
    "faceoff", "hit", "giveaway", "takeaway", "penalty",
    "stoppage", "period-start", "period-end",
    "shot-on-goal", "goal", "missed-shot", "blocked-shot",  # we store these in plays_context too,
    # because "last event before shot X" needs to be able to reference prior shots
}

# Goal is at x = +89 (NHL rink: 200ft long, goals 11ft from each end)
GOAL_X = 89.0
GOAL_Y = 0.0

# Shot-family events already store their full `details` dict in shots.raw_details_json,
# keyed on the same (game_id, event_idx). Storing it a second time on the context row
# would double the JSONB footprint for nothing, so context rows for these carry NULL.
SHOT_FAMILY_FOR_RAW = SHOT_EVENTS

# Player-id keys that are NOT actors. goalieInNetId does not end in "PlayerId" so it
# never matches anyway; this set exists so future exclusions have an obvious home.
ACTOR_KEY_EXCLUDE: set[str] = set()

# plays_context has two actor slots. When an event names more players than that,
# this decides which two land in the columns; the rest stay in raw_details_json.
# Lower number wins. The intent is that slot 1 is the player who DID the thing and
# slot 2 is the player it was done to.
ROLE_PRIORITY: dict[str, int] = {
    # slot 1 candidates: the actor
    "hitting": 0,
    "committed_by": 0,
    "winning": 0,
    "giveaway": 0,
    "takeaway": 0,
    "shooting": 0,
    "scoring": 0,
    "blocking": 0,
    # slot 2 candidates: the recipient
    "drawn_by": 1,
    "hittee": 1,
    "losing": 1,
    # overflow: recoverable from raw_details_json / shots.raw_details_json
    "served_by": 3,
    "assist1": 3,
    "assist2": 4,
}
# An unrecognised role sorts between the recipients and the known overflow, so a
# renamed NHL key still reaches a column instead of being silently dropped.
DEFAULT_ROLE_PRIORITY = 2

_ACTOR_SUFFIX = "playerid"


def _role_from_key(key: str, event_type: str) -> str:
    """'hittingPlayerId' -> 'hitting'; 'drawnByPlayerId' -> 'drawn_by'.

    A bare 'playerId' carries no role of its own, so the event type supplies one:
    a giveaway's playerId becomes role 'giveaway'. Without that, every giveaway and
    takeaway row would share an uninformative role and the two could not be told
    apart on the role column alone.
    """
    base = key[: len(key) - len(_ACTOR_SUFFIX)] if key.lower().endswith(_ACTOR_SUFFIX) else key
    if not base:
        return event_type.replace("-", "_")
    out: list[str] = []
    for ch in base:
        if ch.isupper():
            out.append("_")
            out.append(ch.lower())
        else:
            out.append(ch)
    return "".join(out).lstrip("_")


def _extract_actors(details: dict, event_type: str) -> list[tuple[int, str]]:
    """Return [(player_id, role), ...] ordered by ROLE_PRIORITY, then payload order.

    Payload order is the tiebreaker rather than anything derived, because dicts from
    json.load preserve file order, so two events of the same type resolve identically
    every run. That determinism is what makes the reparse row-for-row reproducible.
    """
    found: list[tuple[int, int, str]] = []   # (priority, payload_index, role) + id
    ids: list[int] = []
    for idx, (key, value) in enumerate(details.items()):
        if key in ACTOR_KEY_EXCLUDE:
            continue
        if not key.lower().endswith(_ACTOR_SUFFIX):
            continue
        if value is None:
            continue
        try:
            pid = int(value)
        except (TypeError, ValueError):
            continue
        role = _role_from_key(key, event_type)
        found.append((ROLE_PRIORITY.get(role, DEFAULT_ROLE_PRIORITY), idx, role))
        ids.append(pid)

    order = sorted(range(len(found)), key=lambda i: (found[i][0], found[i][1]))
    return [(ids[i], found[i][2]) for i in order]


def _parse_mmss(s: str) -> int:
    """'MM:SS' -> total seconds. Returns 0 on malformed input."""
    if not s or ":" not in s:
        return 0
    try:
        m, sec = s.split(":")
        return int(m) * 60 + int(sec)
    except (ValueError, AttributeError):
        return 0


def _normalize_coords(x: float | None, y: float | None,
                       attacks_positive: bool) -> tuple[
                       Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Return (x_raw, y_raw, x_norm, y_norm).

    `attacks_positive` is determined empirically per (game, period, team) from the
    distribution of that team's shot x-coords — see _infer_attack_sides().

    If attacks_positive is True: shot was taken attacking +x, keep as-is.
    If False: flip both axes so the shot ends up on the +x side.
    """
    if x is None or y is None:
        return x, y, None, None

    if attacks_positive:
        return float(x), float(y), float(x), float(y)
    else:
        return float(x), float(y), float(-x), float(-y)


def _infer_attack_sides(plays: list, home_team_id: int, away_team_id: int) -> dict:
    """Determine which x-side each team attacked in each period.

    Returns dict: (period, team_id) -> attacks_positive_bool

    Method: for each (period, team), take the mean xCoord of their shot attempts.
    Real shots cluster tightly in the offensive zone (x > 25 or x < -25 typically),
    so the sign of the mean is a reliable indicator. We use only SOG/goal/missed
    (not blocked, because blocks can happen anywhere).

    Fallback: if a team has 0 shots in a period, we use the opposite of the home
    team's attack side (since they're at opposite ends), and if we don't know either,
    we default to home-attacks-positive — but this only matters for edge cases like
    a shutout period with no shots from one side, which is rare enough to accept.
    """
    # Collect shot x-coords per (period, team)
    buckets: dict[tuple[int, int], list[float]] = {}
    for play in plays:
        if play.get("typeDescKey") not in ("shot-on-goal", "goal", "missed-shot"):
            continue
        details = play.get("details") or {}
        x = details.get("xCoord")
        team = details.get("eventOwnerTeamId")
        period = (play.get("periodDescriptor") or {}).get("number")
        if x is None or team is None or period is None:
            continue
        buckets.setdefault((int(period), int(team)), []).append(float(x))

    # Decide per (period, team)
    decisions: dict[tuple[int, int], bool] = {}
    for (period, team), xs in buckets.items():
        if not xs:
            continue
        mean_x = sum(xs) / len(xs)
        # If mean x is positive, team attacked +x this period
        decisions[(period, team)] = mean_x > 0

    # Fill gaps: if one team in a period has no shots, it must be attacking
    # the opposite side of whichever team does.
    all_periods = {p for (p, _t) in buckets.keys()}
    for p in all_periods:
        home_known = (p, home_team_id) in decisions
        away_known = (p, away_team_id) in decisions
        if home_known and not away_known:
            decisions[(p, away_team_id)] = not decisions[(p, home_team_id)]
        elif away_known and not home_known:
            decisions[(p, home_team_id)] = not decisions[(p, away_team_id)]
        # If neither known, leave missing — caller falls back to a default

    return decisions


def _distance_angle(x_norm: float | None, y_norm: float | None) -> tuple[
                    Optional[float], Optional[float]]:
    """Euclidean distance (ft) and absolute angle (deg) from shot location to goal."""
    if x_norm is None or y_norm is None:
        return None, None
    dx = GOAL_X - x_norm
    dy = GOAL_Y - y_norm
    dist = math.hypot(dx, dy)
    # angle: 0 = straight on, 90 = from the goal line
    if dist == 0:
        return 0.0, 0.0
    angle = math.degrees(math.atan2(abs(dy), max(dx, 0.01)))
    return dist, angle


def _parse_situation(code: str | None, shooter_is_home: bool | None = None) -> tuple[
                      str, bool, int, int]:
    """Parse 4-char situationCode.

    Returns (strength_state, empty_net_somewhere, home_skaters, away_skaters).

    Char layout: [away_goalie][away_skaters][home_skaters][home_goalie]
    Each char is a digit. Goalie positions: 1 = in net, 0 = pulled.
    Skater positions: number of skaters (typically 3-6).

    Examples:
      '1551' -> 5v5 with both goalies
      '1541' -> home has 5 skaters, away has 4 (home on PP)
      '1451' -> home has 5, away has 4 wait no — '1451' = away 4, home 5. Same as above? No:
                chars are a_g=1, a_s=4, h_s=5, h_g=1 — home PP (5v4)
                vs '1541': a_g=1, a_s=5, h_s=4, h_g=1 — away PP (home shorthanded 4v5)

    strength_state is reported from SHOOTER'S perspective: "{shooter_skaters}v{defense_skaters}"
    If shooter_is_home is None (we don't know yet), defaults to home-POV.
    """
    if not code or len(code) != 4:
        return "unknown", False, 0, 0

    try:
        away_goalie = int(code[0])
        away_skaters = int(code[1])
        home_skaters = int(code[2])
        home_goalie = int(code[3])
    except ValueError:
        return "unknown", False, 0, 0

    if shooter_is_home is True:
        strength = f"{home_skaters}v{away_skaters}"
    elif shooter_is_home is False:
        strength = f"{away_skaters}v{home_skaters}"
    else:
        # No shooter context (e.g. for faceoff context rows) — use home POV
        strength = f"{home_skaters}v{away_skaters}"

    empty_net = (away_goalie == 0) or (home_goalie == 0)
    return strength, empty_net, home_skaters, away_skaters


@dataclass
class ShotRow:
    game_id: int
    event_idx: int
    period: int
    period_type: str
    period_seconds: int
    game_seconds: int
    event_type: str
    is_goal: bool
    is_sog: bool
    x_raw: Optional[float]
    y_raw: Optional[float]
    x_norm: Optional[float]
    y_norm: Optional[float]
    distance_ft: Optional[float]
    angle_deg: Optional[float]
    shot_type: Optional[str]
    zone_code: Optional[str]
    shooter_id: Optional[int]
    goalie_id: Optional[int]
    shooter_team_id: int
    defending_team_id: int
    is_home_shot: bool
    situation_code: Optional[str]
    strength_state: str
    empty_net: bool
    home_score_before: Optional[int]
    away_score_before: Optional[int]
    raw_details_json: dict


@dataclass
class ContextRow:
    game_id: int
    event_idx: int
    period: int
    game_seconds: int
    event_type: str
    x: Optional[float]
    y: Optional[float]
    team_id: Optional[int]
    # Added 2026-10-27. All five default to None so existing constructor calls,
    # including the ones in tests/, keep working unchanged.
    actor_1_id: Optional[int] = None
    actor_1_role: Optional[str] = None
    actor_2_id: Optional[int] = None
    actor_2_role: Optional[str] = None
    raw_details_json: Optional[dict] = None


@dataclass
class GameRow:
    game_id: int
    season: int
    game_type: int
    game_date: str
    home_team_id: int
    away_team_id: int
    home_team_abbr: str
    away_team_abbr: str
    venue: Optional[str]
    home_score: Optional[int]
    away_score: Optional[int]
    game_state: str


@dataclass
class ParseResult:
    game: GameRow
    shots: list[ShotRow] = field(default_factory=list)
    contexts: list[ContextRow] = field(default_factory=list)
    parse_warnings: list[str] = field(default_factory=list)
    # Shot events (SHOT_EVENTS) that never made it into `shots`, because the
    # team was missing or the play raised an error before it was stored. Each
    # one also has a line in parse_warnings. ingest/run.py writes both counts
    # to ingest_log, and ingest/check_ingest.py stops the refresh if any game
    # dropped a shot.
    shots_dropped: int = 0


def _parse_game(payload: dict) -> GameRow:
    """The one `games` row: who played, when, where, and the final score."""
    home, away = payload["homeTeam"], payload["awayTeam"]
    return GameRow(
        game_id=int(payload["id"]),
        season=int(payload.get("season", 0)),
        game_type=int(payload.get("gameType", 0)),
        game_date=payload.get("gameDate", ""),
        home_team_id=int(home["id"]),
        away_team_id=int(away["id"]),
        home_team_abbr=home.get("abbrev", ""),
        away_team_abbr=away.get("abbrev", ""),
        venue=(payload.get("venue") or {}).get("default"),
        home_score=home.get("score"),
        away_score=away.get("score"),
        game_state=payload.get("gameState", ""),
    )


@dataclass
class _Clock:
    """When a play happened."""
    period: int
    period_type: str
    period_seconds: int
    game_seconds: int


def _parse_clock(play: dict) -> _Clock:
    descriptor = play.get("periodDescriptor") or {}
    period = int(descriptor.get("number", 0))
    period_seconds = _parse_mmss(play.get("timeInPeriod", "0:00"))
    # Periods 1-3 are 20 minutes. Every overtime is counted as 20 too, which is only
    # exact in the playoffs, but no later period follows a regular-season overtime
    # except the shootout.
    before = 1200 * min(period - 1, 3)
    if period > 3:
        before += (period - 4) * 1200
    return _Clock(period, descriptor.get("periodType", ""), period_seconds,
                  before + period_seconds)


def _attacks_positive(attack_sides: dict, period: int, team_id: int, other_id: int) -> bool:
    """Was this team shooting at the +x net this period?

    If the team's side isn't known, it's the opposite of the other team's. If neither
    is known, fall back on the old convention (the away side of an even period).
    """
    other_side = attack_sides.get((period, other_id), period % 2 == 0)
    return attack_sides.get((period, team_id), not other_side)


def _shooting_at_empty_net(situation: str | None, is_home: bool) -> bool:
    """True when the goalie the shooter is facing has been pulled."""
    if not situation or len(situation) != 4:
        return False
    return situation[0 if is_home else 3] == "0"   # away goalie first, home goalie last


def _parse_shot(play: dict, idx: int, clock: _Clock, game: GameRow, attack_sides: dict,
                score: dict) -> ShotRow:
    """One `shots` row. `score` is the score before this shot, by team id."""
    event_type = play["typeDescKey"]
    details = play["details"]
    situation = play.get("situationCode")
    team_id = details["eventOwnerTeamId"]
    is_home = team_id == game.home_team_id
    defending = game.away_team_id if is_home else game.home_team_id

    x_raw, y_raw, x_norm, y_norm = _normalize_coords(
        details.get("xCoord"), details.get("yCoord"),
        _attacks_positive(attack_sides, clock.period, team_id, defending))
    distance, angle = _distance_angle(x_norm, y_norm)
    strength = _parse_situation(situation, shooter_is_home=is_home)[0]

    return ShotRow(
        game_id=game.game_id,
        event_idx=idx,
        period=clock.period,
        period_type=clock.period_type,
        period_seconds=clock.period_seconds,
        game_seconds=clock.game_seconds,
        event_type=event_type,
        is_goal=event_type == "goal",
        is_sog=event_type in SOG_EVENTS,
        x_raw=x_raw, y_raw=y_raw,
        x_norm=x_norm, y_norm=y_norm,
        distance_ft=distance, angle_deg=angle,
        shot_type=details.get("shotType"),
        zone_code=details.get("zoneCode"),
        shooter_id=details.get("shootingPlayerId") or details.get("scoringPlayerId"),
        goalie_id=details.get("goalieInNetId"),
        shooter_team_id=team_id,
        defending_team_id=defending,
        is_home_shot=is_home,
        situation_code=situation,
        strength_state=strength,
        empty_net=_shooting_at_empty_net(situation, is_home),
        home_score_before=score["home"],
        away_score_before=score["away"],
        raw_details_json=details,
    )


def _parse_context(play: dict, idx: int, clock: _Clock, game_id: int) -> ContextRow:
    """One `plays_context` row: what happened, where, and up to two players involved."""
    event_type = play["typeDescKey"]
    details = play.get("details") or {}
    x, y = details.get("xCoord"), details.get("yCoord")
    actors = _extract_actors(details, event_type) + [(None, None)] * 2
    return ContextRow(
        game_id=game_id,
        event_idx=idx,
        period=clock.period,
        game_seconds=clock.game_seconds,
        event_type=event_type,
        x=float(x) if x is not None else None,
        y=float(y) if y is not None else None,
        team_id=details.get("eventOwnerTeamId"),
        actor_1_id=actors[0][0],
        actor_1_role=actors[0][1],
        actor_2_id=actors[1][0],
        actor_2_role=actors[1][1],
        raw_details_json=None if event_type in SHOT_FAMILY_FOR_RAW else details,
    )


def parse_pbp(payload: dict) -> ParseResult:
    """Turn one game's play-by-play into database rows.

    Goes through the plays in order. A shot gets a `shots` row, and every play the xG
    model might look back at gets a `plays_context` row (shots included). A play that
    can't be read is skipped and written down, never dropped quietly.
    """
    game = _parse_game(payload)
    result = ParseResult(game=game)
    plays = payload.get("plays", [])
    attack_sides = _infer_attack_sides(plays, game.home_team_id, game.away_team_id)
    score = {"home": 0, "away": 0}

    for idx, play in enumerate(plays):
        shot_lost = False
        try:
            event_type = play.get("typeDescKey", "")
            shot_lost = event_type in SHOT_EVENTS   # until its row is stored
            clock = _parse_clock(play)

            if event_type in SHOT_EVENTS:
                if (play.get("details") or {}).get("eventOwnerTeamId") is None:
                    result.parse_warnings.append(f"shot at idx {idx} missing eventOwnerTeamId")
                    result.shots_dropped += 1
                    continue
                shot = _parse_shot(play, idx, clock, game, attack_sides, score)
                result.shots.append(shot)
                shot_lost = False
                if shot.is_goal:   # after the row is made: it holds the score before the shot
                    score["home" if shot.is_home_shot else "away"] += 1

            if event_type in CONTEXT_EVENTS:
                result.contexts.append(_parse_context(play, idx, clock, game.game_id))

        except (KeyError, ValueError, TypeError) as e:
            result.parse_warnings.append(f"play idx {idx}: {type(e).__name__}: {e}")
            result.shots_dropped += shot_lost

    return result
