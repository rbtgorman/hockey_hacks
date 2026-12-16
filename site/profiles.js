/* Shared by profiles.html, team.html, player.html and matchup.html.
   Everything drawn here comes from site/data/profiles_index.json (the metric
   registry, league figures, team and player lists) and one profile file.
   Metrics are drawn in registry order, so a new metric shows up with no page change. */

const $ = (id) => document.getElementById(id);

function h(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (v != null) e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}

async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`HTTP ${r.status} for ${path}`);
  return r.json();
}

const loadIndex = () => getJSON("data/profiles_index.json");

function fmt(v, kind) {
  if (v == null || Number.isNaN(v)) return "–";
  switch (kind) {
    case "int": return Math.round(v).toLocaleString("en-US");
    case "dec1": return v.toFixed(1);
    case "dec2": return v.toFixed(2);
    case "pct": return (v * 100).toFixed(1) + "%";
    case "signed": {
      // Round first, so a tiny negative shows as 0.0 rather than −0.0.
      const r = Math.round(v * 10) / 10;
      return (r > 0 ? "+" : r < 0 ? "−" : "") + Math.abs(r).toFixed(1);
    }
    case "min": return Math.round(v).toLocaleString("en-US") + " min";
    default: return String(v);
  }
}

const SAMPLE_WORDS = {
  gp: "games", toi: "minutes", toi_5v5: "5-on-5 minutes", toi_pp: "power-play minutes",
  toi_pk: "penalty-kill minutes", att: "unblocked shots", sa: "unblocked shots faced",
};
const sampleText = (key, n) => `${Math.round(n).toLocaleString("en-US")} ${SAMPLE_WORDS[key] || key}`;

function seasonInProgress(index, season) {
  return !!index.seasons.find((s) => s.season === season)?.in_progress;
}

const ordinal = (n) => {
  const t = n % 100, u = n % 10;
  return n + (t >= 11 && t <= 13 ? "th" : u === 1 ? "st" : u === 2 ? "nd" : u === 3 ? "rd" : "th");
};

/* The one-line explanation of the rank badges. noun is "teams", "forwards" and so on. */
function rankLegend(noun) {
  return h("p", { class: "hint legend" },
    "Ranks: 1st is best. ",
    h("span", { class: "key top" }, "Green"), " is the top third, ",
    h("span", { class: "key mid" }, "gray"), " the middle third, ",
    h("span", { class: "key bot" }, "red"), " the bottom third. ",
    "Where lower is better (like goals against), the lowest is 1st. ",
    noun === "teams"
      ? "Early in a season some ranks are out of fewer than 32, because a team without enough minutes yet is left out."
      : `Early in a season some ranks are out of fewer ${noun}, because anyone without enough minutes yet is left out.`);
}

/* One tile per metric, grouped under the registry's headings.
   row.ranks[key] = [rank, pool size, tied, tier], worked out by export/profiles.py. */
function renderTiles(root, metrics, row, league, noun) {
  root.replaceChildren();
  const groups = [];
  for (const m of metrics) {
    let g = groups.find((x) => x.name === m.group);
    if (!g) groups.push((g = { name: m.group, items: [] }));
    g.items.push(m);
  }
  for (const g of groups) {
    const grid = h("div", { class: "stats" });
    for (const m of g.items) {
      const v = row.values[m.key];
      const n = row.counts[m.sample] ?? 0;
      const thin = m.min > 0 && n < m.min;
      const lgv = league ? league[m.key] : null;
      let lg = null, vs = null;
      if (lgv != null && v != null) lg = h("span", { class: "lg" }, "League average: " + fmt(lgv, m.fmt));
      const rk = m.better && !thin && row.ranks ? row.ranks[m.key] : null;
      if (rk) {
        const [rank, n, tied, tier] = rk;
        vs = h("span", { class: "vs " + tier },
          `${tied ? "T-" : ""}${ordinal(rank)} out of ${n}${noun === "teams" ? "" : " " + noun}`);
      }
      const smp = thin
        ? `Only ${sampleText(m.sample, n)}. Needs ${m.min.toLocaleString("en-US")} before this means much.`
        : m.min > 0 ? `Based on ${sampleText(m.sample, n)}` : null;
      grid.append(h("div", { class: "stat" + (thin ? " thin" : "") },
        h("span", { class: "k" }, m.label),
        h("span", { class: "v" + (rankClass(rk) ? " hl " + rankClass(rk) : "") }, fmt(v, m.fmt)),
        lg,
        vs,
        h("span", { class: "d" }, m.define),
        smp ? h("span", { class: "smp" }, smp) : null));
    }
    root.append(h("section", {}, h("div", { class: "section-head" }, h("h2", {}, g.name)), grid));
  }
}

/* The best and worst ranks, pulled to the top: up to three from the top third and three
   from the bottom third, furthest out first. */
function renderStandouts(root, metrics, row, noun) {
  const ranked = metrics.map((m) => ({ m, rk: row.ranks?.[m.key], thin: (row.counts[m.sample] ?? 0) < m.min }))
    .filter((x) => x.rk && !x.thin).map((x) => ({ ...x, at: x.rk[0] / x.rk[1] }));
  const name = (m) => m.label + (m.group.includes("5-on-5") ? " (5-on-5)" : "");
  const list = (title, tier, dir, none) => {
    const xs = ranked.filter((x) => x.rk[3] === tier).sort((a, b) => dir * (a.at - b.at)).slice(0, 3);
    return h("div", {}, h("h3", {}, title), xs.length
      ? h("ol", {}, ...xs.map(({ m, rk }) => h("li", { class: rankClass(rk) }, h("span", {}, name(m)),
          h("b", {}, fmt(row.values[m.key], m.fmt)), h("small", {}, `${rk[2] ? "T-" : ""}${ordinal(rk[0])} of ${rk[1]}`))))
      : h("p", { class: "hint" }, none));
  };
  if (!ranked.length) {
    root.replaceChildren(h("p", { class: "hint" }, `Not enough games or minutes yet to rank against other ${noun}.`));
    return;
  }
  root.replaceChildren(h("div", { class: "standouts" },
    list("Best at", "top", 1, "Nothing in the top third this season."),
    list("Worst at", "bot", -1, "Nothing in the bottom third this season.")));
}

/* Shot zones: attempts, share of all attempts, goals, xG, xG per shot, with a
   league share to compare against when one is given. */
function renderZones(root, zoneDefs, zones, leagueZones, caption) {
  const total = Object.values(zones).reduce((s, z) => s + z[0], 0);
  const ltotal = leagueZones ? Object.values(leagueZones).reduce((s, z) => s + z[0], 0) : 0;
  const max = Math.max(0.01, ...zoneDefs.map((d) => (zones[d.key]?.[0] || 0) / (total || 1)),
    ...zoneDefs.map((d) => leagueZones ? (leagueZones[d.key]?.[0] || 0) / (ltotal || 1) : 0));
  const head = ["Where from", "Shots", "Share", leagueZones ? "League share" : null, "Goals", "xG", "xG per shot"]
    .filter(Boolean).map((t) => h("th", {}, t));
  const body = zoneDefs.map((d) => {
    const [a, g, x] = zones[d.key] || [0, 0, 0];
    const sh = total ? a / total : 0;
    const cells = [
      h("td", { title: d.define }, d.label),
      h("td", {}, a.toLocaleString("en-US")),
      null,
    ];
    // Share against the league's: how far off if every shot were an independent draw.
    const lsh = leagueZones && ltotal ? (leagueZones[d.key]?.[0] || 0) / ltotal : null;
    const sc = lsh && total * lsh >= 5 ? luckClass((sh - lsh) / Math.sqrt(lsh * (1 - lsh) / total)) : "";
    cells[2] = h("td", { class: sc || null }, h("span", { class: "bar", style: `width:${Math.round(60 * sh / max)}px` }), " ",
      sc ? ARROWS[sc] + " " : "", (sh * 100).toFixed(1) + "%");
    const gc = goalsClass(g, x);
    if (leagueZones) {
      const ls = ltotal ? (leagueZones[d.key]?.[0] || 0) / ltotal : 0;
      cells.push(h("td", {}, h("span", { class: "bar lg", style: `width:${Math.round(60 * ls / max)}px` }), " ", (ls * 100).toFixed(1) + "%"));
    }
    cells.push(h("td", { class: gc || null }, (gc ? ARROWS[gc] + " " : "") + g), h("td", {}, x.toFixed(1)), h("td", {}, a ? (x / a).toFixed(3) : "–"));
    return h("tr", {}, ...cells);
  });
  root.replaceChildren(
    h("p", { class: "hint" }, caption),
    h("div", { class: "tablewrap" }, h("table", {}, h("thead", {}, h("tr", {}, ...head)), h("tbody", {}, ...body))),
    h("details", {}, h("summary", {}, "How the zones are drawn"),
      h("ul", {}, ...zoneDefs.map((d) => h("li", {}, h("b", {}, d.label + ": "), d.define)))));
}

/* Every season side by side for a few headline metrics. */
function renderSeasons(root, metrics, keys, seasons) {
  const ms = keys.map((k) => metrics.find((m) => m.key === k)).filter(Boolean);
  const head = h("tr", {}, h("th", {}, "Season"), ...ms.map((m) => h("th", { title: m.define }, m.label)));
  const rows = seasons.map((s) => h("tr", {}, h("td", {}, s.label),
    ...ms.map((m) => {
      const thin = m.min > 0 && (s.counts[m.sample] ?? 0) < m.min;
      const rk = !thin && m.better ? s.ranks?.[m.key] : null;
      return h("td", { class: thin ? "thin" : rankClass(rk) || null }, fmt(s.values[m.key], m.fmt),
        rk ? h("span", { class: "sub" }, `${rk[2] ? "T-" : ""}${ordinal(rk[0])}`) : null);
    })));
  root.replaceChildren(h("div", { class: "tablewrap" },
    h("table", {}, h("thead", {}, head), h("tbody", {}, ...rows))));
}

function seasonSelect(sel, seasons, current, onChange) {
  sel.replaceChildren(...seasons.map((s) => h("option", { value: s.season }, s.label)));
  sel.value = String(current);
  sel.addEventListener("change", () => onChange(Number(sel.value)));
}

function setParam(name, value) {
  const u = new URL(location.href);
  u.searchParams.set(name, value);
  history.replaceState(null, "", u);
}

function showError(root, msg) {
  root.replaceChildren(h("p", { class: "note warn" }, msg));
}

const POS_NAMES = { C: "Center", L: "Left wing", R: "Right wing", D: "Defense", G: "Goalie" };

function updatedLine(index) {
  const d = new Date(index.generated_at);
  return "Updated " + d.toLocaleDateString("en-US", { month: "long", day: "numeric", year: "numeric" });
}

/* The note every profile shows about the model behind the xG. */
const XG_NOTE_HTML = "<p class=\"note\"><strong>About the xG here.</strong> It comes from the shot model, <span class=\"mv\"></span>, which was retrained in November 2026 because the NHL started calling a lot more shots tip-ins (<a href=\"index.html#v13\">the story</a>). It doesn't know who's shooting or who's in net, on purpose: that's what makes goals minus xG mean something (<a href=\"index.html#finishing\">why</a>). Every number says what it's based on, and the ones with too little behind them are greyed out.</p>";

/* Team colors for the tiles and player search on profiles.html, and the team, player and matchup pages: [background, letters, name, stripe, stripe].
   From the NHL's own logo files (assets.nhle.com/logos/nhl/svg/XXX_light.svg), led by the
   color each team's NHL.com site uses or its home sweater. Tampa's blue and Anaheim's
   orange are from their NHL.com sites. Vancouver's green isn't in the logo file; it's the
   NHL.com palette's green. Letters are 3:1 or better, names 4.5:1. Arizona is gray: the
   team is gone. */
const TEAM_COLORS = {
  ANA: ["#d14900", "#010101", "#010101", "#010101", "#89734c"],
  ARI: ["#ccd3d7", "#59636a", "#4b545a", "#a9b3b9", "#a9b3b9"],
  BOS: ["#010101", "#ffb81c", "#ffffff", "#ffb81c", "#ffffff"],
  BUF: ["#003087", "#ffb81c", "#ffffff", "#ffb81c", "#ffffff"],
  CAR: ["#cd001a", "#ffffff", "#ffffff", "#010101", "#a2aaad"],
  CBJ: ["#041e42", "#ffffff", "#ffffff", "#c8102e", "#a2aaad"],
  CGY: ["#c8102e", "#f1be48", "#ffffff", "#f1be48", "#ffffff"],
  CHI: ["#c8102e", "#ffffff", "#ffffff", "#010101", "#ffffff"],
  COL: ["#862633", "#ffffff", "#ffffff", "#236192", "#c1c6c8"],
  DAL: ["#00843d", "#ffffff", "#ffffff", "#010101", "#ffffff"],
  DET: ["#c8102e", "#ffffff", "#ffffff", "#ffffff", "#ffffff"],
  EDM: ["#00205b", "#cf4520", "#ffffff", "#cf4520", "#ffffff"],
  FLA: ["#c8102e", "#ffffff", "#ffffff", "#041e42", "#b9975b"],
  LAK: ["#010101", "#a2aaad", "#ffffff", "#a2aaad", "#ffffff"],
  MIN: ["#154734", "#ddcba4", "#ffffff", "#a6192e", "#eaaa00"],
  MTL: ["#a6192e", "#ffffff", "#ffffff", "#ffffff", "#001e62"],
  NJD: ["#cd001a", "#ffffff", "#ffffff", "#010101", "#ffffff"],
  NSH: ["#ffb81c", "#041e42", "#041e42", "#041e42", "#ffffff"],
  NYI: ["#003087", "#fc4c02", "#ffffff", "#fc4c02", "#ffffff"],
  NYR: ["#0033a0", "#ffffff", "#ffffff", "#c8102e", "#ffffff"],
  OTT: ["#010101", "#c8102e", "#ffffff", "#c8102e", "#b9975b"],
  PHI: ["#dc4405", "#010101", "#010101", "#010101", "#ffffff"],
  PIT: ["#010101", "#ffb81c", "#ffffff", "#ffffff", "#ffb81c"],
  SEA: ["#041c2c", "#9cdbd9", "#ffffff", "#6ba4b8", "#c8102e"],
  SJS: ["#00778b", "#ffffff", "#ffffff", "#010101", "#e57200"],
  STL: ["#006ac6", "#ffb81c", "#ffffff", "#ffb81c", "#ffffff"],
  TBL: ["#122797", "#ffffff", "#ffffff", "#ffffff", "#ffffff"],
  TOR: ["#00205b", "#ffffff", "#ffffff", "#ffffff", "#ffffff"],
  UTA: ["#6cace4", "#010101", "#010101", "#010101", "#ffffff"],
  VAN: ["#00205b", "#ffffff", "#ffffff", "#00843d", "#ffffff"],
  VGK: ["#333f48", "#b9975b", "#ffffff", "#b9975b", "#010101"],
  WPG: ["#041e42", "#ffffff", "#ffffff", "#a6192e", "#a2aaad"],
  WSH: ["#c8102e", "#ffffff", "#ffffff", "#041e42", "#ffffff"],
};

/* The colors as CSS variables --t0 to --t4, plus --tline for thin rules and bars on the
   ice background: the main color, or the letter color where the main one is too pale. */
const PALE_TEAMS = ["ARI", "NSH", "UTA"];
function teamStyle(abbr) {
  const c = TEAM_COLORS[abbr];
  if (!c) return null;
  return c.map((v, i) => `--t${i}:${v}`).join(";") + `;--tline:${PALE_TEAMS.includes(abbr) ? c[1] : c[0]}`;
}
