# MicroDuck workbench

A web page for the training jobs on your own PC. Start, queue and stop Isaac Lab and mjlab runs, watch curves and logs, compare runs, and continue from a checkpoint. It lists runs started from a terminal too.

This is phase 1. Evaluation, simulation viewing and CAD editing are not in it yet. It never talks to a robot or drives motors.

## Start it

You need Linux, [uv](https://docs.astral.sh/uv/) and Node.js 22 or newer.

```bash
cd software/workbench
cp workbench.example.toml workbench.toml   # then check the two engine folders in it
./start.sh
```

Open <http://127.0.0.1:8200>. The first start downloads packages and builds the page.

Try **先試跑** first: it runs 64 environments for 5 iterations with the settings in the form. For a task that has never been trained, this also fills the reward table, because the weights shown there are read from the newest run of that task.

## What to know before a long run

- One job runs at a time and the rest wait. The queue does not know about training you started in a terminal; the home page lists what else is using the GPU.
- Each job runs as its own systemd user service, so closing the browser or restarting the workbench does not stop it. If systemd is not available it falls back to a detached process.
- Logging out can end user services. Run `loginctl enable-linger` once if jobs should continue after you log out.
- Stopping a job keeps the checkpoints already saved. Progress since the last one is lost.
- Only reward weights you change are sent. Weights that a curriculum changes during training cannot be edited here.

## Security

The server listens on `127.0.0.1` and has no login. Do not set `host` to `0.0.0.0`: anyone who can reach the page can start jobs on your PC. To use it from a phone, put it behind something that checks who you are, such as Tailscale Serve, and add that host name to `allowed_hosts`.

## How it is built

| Part | Libraries |
| --- | --- |
| `backend/` | FastAPI, SQLModel on SQLite, psutil, TensorBoard's event format |
| `frontend/` | React, TypeScript, Vite, Mantine, TanStack Query, ECharts |

Training settings are defined once, in `backend/src/workbench/engines.py`. After changing them, run `npm run api` in `frontend/` to regenerate the TypeScript types; the build then fails wherever the page no longer matches. API documentation is at `/api/docs`.

```bash
cd backend && uv run pytest && uv run ruff check
cd frontend && npm test && npm run build
CHROMIUM=/path/to/chromium npm run e2e     # the whole app in a browser, with a stand-in trainer
```

For page development, run `./start.sh` and, in a second terminal, `npm run dev` in `frontend/`.

## What has been verified (2026-12-24)

| Check | Result |
| --- | --- |
| Backend tests, page tests, browser test with a stand-in trainer | Pass |
| Curves and comparison with three real Isaac Lab runs (up to 20,000 iterations) | Works |
| Real mjlab training with this command form (16 environments, 2 iterations, CPU) | Works |
| Isaac Lab and mjlab training on an RTX 5090, started through the API (64 environments, 5 iterations each) | Works |
| Jobs as systemd user services, surviving a workbench restart, and stopping cleanly | Works |
| GPU readings match `nvidia-smi` | Yes |
| Long runs with thousands of environments | **Not run yet** |
| Jobs continuing after you log out | **Not run yet** |
