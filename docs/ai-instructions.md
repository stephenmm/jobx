# Rules to give your AI coding tool

Copy this into the file your tool reads in every session: `~/.claude/CLAUDE.md` for Claude Code, `~/.codex/AGENTS.md` for Codex,
`~/.gemini/GEMINI.md` for Gemini CLI. Change the numbers to fit your machines (`jobx machines` shows them).

```markdown
# Heavy jobs: use jobx

A job is heavy if it may use more than about 3 GB of memory, use the graphics card hard, or keep many cores busy for more than a
couple of minutes: renders, simulations, model training, large builds and test suites.

**Start every heavy job with `jobx`, never directly.** This includes jobs started by subagents. jobx picks a machine, waits for
room and enforces the limits.

- One job, output shown live: `jobx --mem 8G --cpus 4 bake.py --quality high`
- Several jobs, or a long one: `jobx --queue --mem 8G bake.py` prints a job number and returns. Then `jobx list`, `jobx log N`,
  `jobx wait N [N ...]` (the exit code is not 0 if a job failed), `jobx cancel N`.
- Add `--gpu` if it uses the graphics card, and `--time 6:00:00` if it needs more than 2 hours. Defaults: 4 GB, 2 threads.
- A program or a quoted shell line works too: `jobx --mem 6G --cpus 8 python -m pytest -q`.
- Ask for what the job really needs. A job that goes over its memory is stopped; read the message, then raise `--mem`. Don't get
  around a limit by running the job without jobx.
- `jobx --where SCRIPT` shows which machine it would pick, and why.
- A queued job uses the files as they are when it starts, so don't edit them while it waits.
- Only cancel jobs you started yourself.
- If it waits because memory is not really free, tell the user what it waits for; don't use `--now` unless they say so.

Small, quick work runs directly as usual. More: `jobx --help`.
```
