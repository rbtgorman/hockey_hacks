/* The color system, shared by every page: how a number earns a highlight, and the key that
   explains it. Colors only ever sit BEHIND a number; the number itself stays black.
   A page asks for a key with <div data-key="luck rank best mark"></div>.

   hot2 / cold2   further from expected than luck usually explains (past 1.96 sd, 1 in 20)
   hot1 / cold1   leaning that way (past 1.28 sd, 1 in 5): could easily be luck
   top2 / top1    top 15% / rest of the top third of the league
   bot1 / bot2    rest of the bottom third / bottom 15%
   best           the most on this team
   mark           the one thing to take away */
const LEAN = 1.2816, SURE = 1.96;

function luckClass(z) {
  if (z == null || !isFinite(z) || Math.abs(z) < LEAN) return "";
  return (z > 0 ? "hot" : "cold") + (Math.abs(z) >= SURE ? 2 : 1);
}
/* Goals against xG, as a count: sd is about the square root of xG. Under 3 xG there's too
   little to call, so no color. */
const goalsClass = (goals, xg) => (xg >= 3 ? luckClass((goals - xg) / Math.sqrt(xg)) : "");

/* rank = [rank, pool, tied, tier] from the profile files. */
function rankClass(rank) {
  if (!rank) return "";
  const [r, n, , tier] = rank, strong = Math.ceil(0.15 * n);
  if (tier === "top") return r <= strong ? "top2" : "top1";
  if (tier === "bot") return r > n - strong ? "bot2" : "bot1";
  return "";
}
const ARROWS = { hot2: "▲", hot1: "△", cold2: "▼", cold1: "▽" };

const KEY_PARTS = {
  luck: ["Compared with what you'd expect", [
    ["hot2", "▲ More than luck usually explains"],
    ["hot1", "△ Leaning more, could be luck"],
    ["cold1", "▽ Leaning less, could be luck"],
    ["cold2", "▼ Less than luck usually explains"]]],
  rank: ["Compared with the rest of the league", [
    ["top2", "Top 15% (top 5 of 32 teams)"],
    ["top1", "Rest of the top third"],
    ["bot1", "Rest of the bottom third"],
    ["bot2", "Bottom 15%"]]],
  best: ["On this team", [["best", "★ Most on the team"]]],
  mark: ["In the writing", [["mark", "The main thing to take away"]]],
};
function drawKeys() {
  for (const box of document.querySelectorAll("[data-key]")) {
    box.className = "colorkey";
    box.innerHTML = box.dataset.key.split(" ").map((k) => {
      const [title, items] = KEY_PARTS[k];
      return `<div><b>${title}</b><ul>${items.map(([c, t]) => `<li><span class="${c}">${t}</span></li>`).join("")}</ul></div>`;
    }).join("") + `<p>No color means nothing unusual. <a href="methods.html#colors">What the colors mean</a></p>`;
  }
}
drawKeys();
