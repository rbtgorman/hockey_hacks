"""Test export/morning.sh and the refresh lock in a throwaway repo (standard library only).

    python tests/test_morning.py

A fake python stands in for every step (it writes a data file, and fails at the step named
in FAIL_AT), a fake gh writes down the issue, and "GitHub" is a local folder. Nothing real
is refreshed, committed, pushed or opened.
"""
import fcntl
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAKE_PY = r'''#!/bin/bash
if [ "$*" = "-m ingest.season" ]; then exec python3 "$SEASON_PY"; fi
echo "$*" >> "$CALLS"
echo "secret /home/someone/path on host-7"
if [ -n "$FAIL_AT" ] && [[ "$*" == *"$FAIL_AT"* ]]; then exit 1; fi
case "$*" in
  *export.goal_map*) [ -n "$NO_NEWS" ] || { echo new > site/data/goal_map.json; echo x > site/data/new_player.json; } ;;
  *report_test_to_date*) echo "20262027 to date: fake" ;;
  *export.linemates*) [ -z "$EDIT" ] || echo edit >> notes.txt ;;
  -c*) echo "Morning update: data through January 1, 2027, 600 games in 2026-27" ;;
esac
exit 0
'''
# The real ingest/season.py, on the date in ON and with a made-up SEASONS (no config.py, no
# packages needed).
SEASON_PY = f'''
import datetime, os, sys, types
sys.path.insert(0, {str(ROOT)!r})
class Day(datetime.date):
    today = classmethod(lambda c: c.fromisoformat(os.environ.get("ON", "2026-12-22")))
datetime.date = Day
from ingest import season
config = types.ModuleType("ingest.config")
config.SEASONS, config.SEASON_GAMES = [(20262027, "2026-09-25", "2027-07-15")], {{20262027: 1344}}
if "line" in os.environ.get("ADDED", ""): config.SEASONS.append((20272028, "2027-09-25", "2028-07-15"))
if "games" in os.environ.get("ADDED", ""): config.SEASON_GAMES[20272028] = 1344
sys.modules["ingest.config"] = config
sys.exit(season.main())
'''
FAKE_GH = '#!/bin/bash\nprintf "%s\\n" "$@" >> "$ISSUES"\n'


class Repo:
    def __init__(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.repo, self.hub, bin_ = self.tmp / "repo", self.tmp / "hub.git", self.tmp / "bin"
        self.calls, self.issues = self.tmp / "calls", self.tmp / "issues"
        for d in (self.repo / "export", self.repo / "site/data", self.repo / "results/test_to_date", self.repo / ".venv/bin", bin_):
            d.mkdir(parents=True)
        for s in ("morning.sh", "refresh.sh"):
            shutil.copy(ROOT / "export" / s, self.repo / "export" / s)
        for p, text in ((self.repo / ".venv/bin/python", FAKE_PY), (bin_ / "gh", FAKE_GH)):
            p.write_text(text)
            p.chmod(0o755)
        for p, text in {".gitignore": ".venv/\nlogs/\n", "site/data/goal_map.json": "old\n", "notes.txt": "n\n",
                        "results/test_to_date/summary.csv": "a\n", "results/test_to_date.log": "20262027 to date: fake\n"}.items():
            (self.repo / p).write_text(text)
        (self.tmp / "season.py").write_text(SEASON_PY)
        self.env = {"SEASON_PY": str(self.tmp / "season.py"), "HOME": str(self.tmp), "PATH": f"{bin_}:/usr/local/bin:/usr/bin:/bin", "CALLS": str(self.calls), "ISSUES": str(self.issues),
                    "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.hub)], check=True, env=self.env)
        self.git("init", "-q", "-b", "main")
        self.git("add", "-A")
        self.git("commit", "-qm", "start")
        self.git("remote", "add", "origin", str(self.hub))
        self.git("push", "-q", "-u", "origin", "main")
        self.start = self.git("rev-parse", "HEAD")

    def git(self, *a):
        return subprocess.run(["git", *a], cwd=self.repo, env=self.env, check=True, capture_output=True, text=True).stdout.strip()

    def run(self, *a, script="morning.sh", **env):
        r = subprocess.run(["bash", f"export/{script}", *a], cwd=self.repo, env={**self.env, **env}, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def hub_head(self):
        return subprocess.run(["git", "rev-parse", "main"], cwd=self.hub, env=self.env, capture_output=True, text=True).stdout.strip()

    issue = property(lambda s: s.issues.read_text() if s.issues.exists() else "")
    ran = property(lambda s: s.calls.read_text() if s.calls.exists() else "")
    clean = property(lambda s: s.git("status", "--porcelain") == "")
    untouched = property(lambda s: s.hub_head() == s.start == s.git("rev-parse", "HEAD"))


def good_day(r):
    code, out = r.run()
    files = r.git("show", "--name-only", "--format=", "HEAD").split()
    yield "pushes one commit", code == 0 and r.hub_head() == r.git("rev-parse", "HEAD") and r.git("rev-parse", "HEAD~1") == r.start, out
    yield "with only the data files", sorted(files) == ["site/data/goal_map.json", "site/data/new_player.json"], files
    yield "checks v1.4.1 before that, never touches the simulator", "model.check_scored" in r.ran and "sim." not in r.ran and "test_sim" not in r.ran, r.ran
    yield "no issue, folder clean", not r.issue and r.clean, r.issue
    yield "no attribution lines", r.git("log", "-1", "--format=%b") == "", ""


def no_news(r):
    code, out = r.run(NO_NEWS="1")
    yield "no new games: nothing pushed, no issue", code == 0 and r.untouched and not r.issue and "no new games" in out, out


def failing(at, name):
    def case(r):
        code, out = r.run(FAIL_AT=at)
        want = f"issue\ncreate\n--title\nMorning update failed: {name}\n--body\nStep: {name}\nDate: "
        yield f"fails at '{name}': nothing pushed, files put back", code == 1 and r.untouched and r.clean, out
        yield "  the issue has the step and the date, nothing else", r.issue.startswith(want) and len(r.issue[len(want):].strip()) == 10, r.issue
    return case


def push_fails(r):
    (r.hub / "hooks/pre-receive").write_text("#!/bin/bash\nexit 1\n")
    (r.hub / "hooks/pre-receive").chmod(0o755)
    code, out = r.run()
    yield "push refused: its commit is taken back, issue opened", code == 1 and r.untouched and r.clean and "Step: push to GitHub" in r.issue, out + r.issue
    (r.hub / "hooks/pre-receive").unlink()
    code, out = r.run()
    yield "  and the next run catches up", code == 0 and r.hub_head() != r.start, out


def dirty(r):
    (r.repo / "notes.txt").write_text("half done\n")
    code, out = r.run()
    yield "uncommitted changes: skipped before any step", code == 0 and not r.ran and not r.issue and r.untouched and "skipped" in out, out
    yield "  and they're left alone", (r.repo / "notes.txt").read_text() == "half done\n", ""


def unpushed(r):
    (r.repo / "notes.txt").write_text("mine\n")
    r.git("commit", "-qam", "mine")
    code, out = r.run()
    yield "a commit you never pushed: skipped, not pushed for you", code == 0 and not r.ran and r.hub_head() == r.start, out


def edited_during(r):
    code, out = r.run(EDIT="1")
    yield "you start editing mid-run: skipped, your edit kept", code == 0 and r.untouched and (r.repo / "notes.txt").read_text() == "n\nedit\n" and r.git("status", "--porcelain") == "M notes.txt", out


def locked(r):
    with open(r.repo / ".git/refresh.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        code, out = r.run()
        yield "a refresh is running: the morning job skips", code == 0 and not r.ran and "another refresh" in out, out
        code, out = r.run(script="refresh.sh")
        yield "  and so does a second one by hand", code == 75 and not r.ran, out
    code, out = r.run(script="refresh.sh")
    yield "  once it's done, a run by hand works", code == 0 and "export.linemates" in r.ran, out


def practice(r):
    code, out = r.run("--practice")
    yield "practice: nothing committed, pushed or left behind", code == 0 and r.untouched and r.clean and "Would have pushed" in out, out
    code, out = r.run("--practice", FAIL_AT="model.score")
    yield "practice failure: shows the issue, opens nothing", code == 1 and not r.issue and "Step: score the shots" in out, out


def new_season(r):
    code, out = r.run(ON="2027-09-14")
    yield "Sept 14, 2027: still loads 2026-27", code == 0 and "ingest.run --seasons 20262027" in r.ran and not r.issue, out + r.ran
    r.start = r.git("rev-parse", "HEAD")
    r.calls.unlink()
    for on, added in (("2027-09-15", ""), ("2027-10-12", ""), ("2027-10-12", "line"), ("2027-10-12", "games")):
        code, out = r.run(ON=on, ADDED=added)
        yield f"{on}, 2027-28 has {added or 'nothing'} in config.py: stops before loading, pushes nothing", code == 1 and "ingest.run" not in r.ran and r.untouched and r.clean, out + r.ran
        yield "  and the issue says so", "Morning update failed: new season not set up" in r.issue and "Step: new season not set up" in r.issue, r.issue
        r.issues.unlink()
    code, out = r.run(ON="2027-10-12", ADDED="line games")
    yield "once it has both: loads 2027-28", code == 0 and "ingest.run --seasons 20272028" in r.ran and "fix_shifts --season 20272028" in r.ran and not r.issue, out + r.ran
    code, out = r.run("20262027", script="refresh.sh", ON="2027-10-12")
    yield "a season given by hand still wins", code == 0 and "ingest.run --seasons 20262027" in r.ran, out


CASES = [good_day, new_season, no_news, failing("model.score_fenwick", "score the shots"), failing("model.check_scored", "check that v1.4.1 scored every shot"),
         failing("report_test_to_date", "report on the model"), failing("test_model_page", "run the tests"),
         push_fails, dirty, unpushed, edited_during, locked, practice]


def run_case(case):
    r = Repo()
    try:
        return list(case(r))
    finally:
        shutil.rmtree(r.tmp)


def main():
    f = 0
    with ThreadPoolExecutor(4) as ex:
        for results in ex.map(run_case, CASES):
            for name, ok, detail in results:
                f += not ok
                print(f"  [{'OK' if ok else 'FAIL'}] {name}{'' if ok else ': ' + str(detail)}")
    print("\n" + ("All passed" if not f else f"{f} FAILED"))
    sys.exit(1 if f else 0)


if __name__ == "__main__":
    main()
