# Working in this repository

world-builder generates the world of a game: one seed, played for a long time.
Diverse and surprising landscapes matter more than physical accuracy.

## Where things are

- `src/`: the generator in Rust.
- `experiments/`: the Python prototype, the reference the Rust is checked
  against. It has its own virtual environment, `experiments/.venv` (uv).
- `experiments/data/`: generated worlds and pictures, not in git.
- `WORLD-GENERATION-RC1.md`: the specification.

## Memory limits for tests and world builds

The machine has 15 GB, shared with a desktop and a browser. Six Python worlds
started at once filled it, and the system killed the session.

- One world build, preview or test suite at a time. No pool of worker
  processes, and nothing else heavy beside it.
- Always under a hard limit, so that a mistake fails instead of taking the
  machine down:

      ulimit -v 6000000; export OPENBLAS_NUM_THREADS=2

- Look at `free -g` first. Under 4 GB available, wait or ask.
- Measured for one Python world: 1.6 GB to create at 4 km, 1.3 GB and 8.5
  minutes for a whole run at 2 km. Measure a finer grid alone
  (`/usr/bin/time -v`) before relying on it.
- Try an idea on the coarsest grid that shows it (`--cells 128` or `256`).

## Testing

    cd experiments
    .venv/bin/python -m unittest discover -p 'test_*.py'

The suite takes about 5 minutes. Run the test file concerned while working,
the whole suite at the end. Look at the picture before believing a number.

## Commits

No AI model or agent is ever added to a commit: no `Co-Authored-By`, no
"Generated with", neither author nor committer. Claude's part is recorded in
`CONTRIBUTORS.md` and nowhere else.
