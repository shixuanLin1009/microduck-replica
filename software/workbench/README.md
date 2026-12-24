# MicroDuck workbench

A web page for training and 3D work on your own PC. It never talks to a robot or drives motors.

- **Train:** start, queue and stop Isaac Lab and mjlab runs, watch curves and logs, compare runs, and continue from a checkpoint. Runs started from a terminal are listed too.
- **Watch and steer:** see the simulated robot walk while it trains, or open any checkpoint. For Isaac Lab runs you can tell it where to walk, push it and throw balls at it.
- **Test:** every finished Isaac Lab training is tested: does it follow walking commands, and does it stay up when pushed. The results are on the run's page.
- **Printed parts:** turn, measure and download the parts in your 3MF and STL files. The files are never changed.

Video, ONNX export and editing parts are not in it yet.

## Start it

You need Linux, [uv](https://docs.astral.sh/uv/) and Node.js 22 or newer.

```bash
cd software/workbench
cp workbench.example.toml workbench.toml   # then check the folders in it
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

## The 3D view

- Isaac Lab runs use `backend/src/workbench/isaac/arena.py`, which runs inside Isaac Lab's own environment with one robot. mjlab runs use mjlab's `play` program, which has its own controls in the picture and no pushes or balls.
- During a training the view shows the newest checkpoint and moves on when a newer one is saved. It is a second, small simulation, so it costs some GPU time; switch it off in the training form if you need all of it. If you close the view, it stays closed for that training.
- The robot demonstrates a fixed walk until you give a command. When it falls, it is put back on its feet after 1.5 seconds.
- Balls hit the whole body because the view uses the robot model with full collision shapes. Training and the tests use the walking model, where only the soles collide.
- One view is open at a time. It keeps running until you close it, or until the next training opens its own; a view you opened or steer yourself is not replaced.
- Isaac Lab only installs Viser, which draws the picture, when asked to. For the commit this was tested with (ed56359), run the command below once. `--no-deps` matters: without it, uv downgrades a package that Isaac Lab already has. A later `uv sync` may remove these packages again.

  ```bash
  uv pip install --no-deps --python ~/IsaacLab-3.1/.venv/bin/python \
      viser==1.0.30 msgspec==0.20.0 zstandard==0.25.0
  ```
- mjlab does not record a run's task, so for runs started in a terminal you choose it.

## The test

320 simulated robots run at the same time for 8 seconds, 16 per test: eight walking commands, and twelve pushes (1, 2 and 3 N for 0.2 seconds, from four sides) while walking forward at 0.2 m/s. The speed error compares each robot's mean velocity after the first second with its command. Results are kept in the workbench's state folder. They describe the simulation, not the real robot.

## Open it from another computer

```bash
./install-service.sh
```

This keeps the workbench running in the background, also after a restart of the PC, and opens it to your Tailscale devices at `http://<Tailscale IP>:8200/`. It needs no `sudo`. `./install-service.sh --remove` removes the service; run `loginctl disable-linger` too if nothing else needs your services while you are logged out. To try it without the service, run `./start.sh --tailscale`.

To leave `:8200` out of the address, let Tailscale pass port 80 on. This needs `sudo` once, a free port 80, and stays set after a restart:

```bash
sudo tailscale serve --bg --tcp=80 tcp://localhost:8200
```

These visitors reach the workbench as `127.0.0.1`, so on this path Tailscale alone decides who gets in. `sudo tailscale serve --tcp=80 off` should undo it; `tailscale serve reset` also removes entries of other programs.

The start page lists the projects on the PC, from `[[projects]]` in `workbench.toml`. The workbench passes their ports on to Tailscale as well, so those programs can stay on `127.0.0.1`.

## Security

There is no login. Your Tailscale devices, and people you shared the PC with in Tailscale, can start trainings and steer the simulation, **and can open the other listed projects**. Everyone else is refused, including devices on the same local network. Requests from other web sites and under unknown host names are refused too, and the 3D picture passes through the same checks.

## How it is built

| Part | Libraries |
| --- | --- |
| `backend/` | FastAPI, SQLModel on SQLite, psutil, TensorBoard's event format, trimesh |
| `frontend/` | React, TypeScript, Vite, Mantine, TanStack Query, ECharts, three.js through React Three Fiber |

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
| Backend speed with generated logs shaped like the real ones (18 runs, 34 curves, up to 20,000 iterations), in a cloud container | First opening of a long run after a restart 2.1 s before, 0.7 s now; page files 1.45 MB before, 0.43 MB now |
| The faster log reading on the PC, with the six largest real Isaac Lab logs | Same values as before; a 20,000-iteration log reads in 0.4 s instead of 0.8 s |
| Real mjlab training with this command form (16 environments, 2 iterations, CPU) | Works |
| Isaac Lab and mjlab training on an RTX 5090, started through the API (64 environments, 5 iterations each) | Works |
| Jobs as systemd user services, surviving a workbench restart, and stopping cleanly | Works |
| GPU readings match `nvidia-smi` | Yes |
| 3D view of a real mjlab checkpoint (CPU) and the 16 Dec 2026 print project (29 parts) | Works |
| Steering, pushes, balls and falls in Isaac Lab on the RTX 5090, with a 20,000-iteration policy | Works, at real-time speed |
| Walking with full collision shapes compared with the walking model | No visible difference (3 runs of 8 s each) |
| A 1024-environment training: the 3D view opened, moved on to new checkpoints, and the test ran afterwards | Works |
| Test of the first, an early and the last checkpoint of one run | 83%, 0% and 0% falls while walking; turn error 0.26, 0.27 and 0.05 rad/s |
| Over Tailscale: the page answers only on `127.0.0.1` and the Tailscale IP; start page, 3D view, walking and test results open | Works, a second computer also opened the 3D view |
| Pushes and balls started from the page | Commands accepted; how they look on the page **not confirmed** |
| `install-service.sh` | **Not run yet** |
| Long runs with thousands of environments | **Not run yet** |
| Jobs continuing after you log out | **Not run yet** |

Known limits: of the trunk only a plate at the back collides, so balls sink into the shell before they bounce, and a light ball at 8 m/s can pass partly through. The view simulates on the CPU, at 0.98 times real speed on average while other programs filled the GPU (0.36 times on the GPU); several visitors at once, and watching a training this way, have not been tried since that change. The red line of a push stays where the push started.
