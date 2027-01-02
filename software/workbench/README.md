# MicroDuck workbench

A web page for training and 3D work on your own PC. It never talks to a robot or drives motors.

- **Train:** start, queue and stop Isaac Lab and mjlab runs, watch curves and logs, compare runs, and continue from a checkpoint. Runs started from a terminal are listed too.
- **See a run:** click a run to see its robot walk in 3D, with tests, curves, training logic, code and settings beside it. Rewards and penalties are pinned to the part of the robot they measure, with the reward of each moment.
- **Steer:** **即時操控** opens the simulation of a checkpoint, and the run page of a training shows its newest one. For Isaac Lab runs you can tell the robot where to walk, push it and throw balls at it. A run of another skill repeats its skill instead.
- **Test:** every finished training is tested: does it follow walking commands, and does it stay up when pushed. Skills such as the hop or the kick have a test of their own. Click a test to play what happened.
- **Understand:** the 訓練邏輯 page lists every reward and penalty of the running training or of the code on disk, with its real share of the score, its function, and the file and line where you change it.
- **Simulated world:** the 模擬環境 page lists every parameter of the simulation (motor, friction, voltage, delays, sensor noise, mass, contact, terrain, pushes, physics solver), what each one means, and the file and line where you change it. It also compares the torque of the known motor fits with the data sheet.
- **Look back:** the code and settings of every training are saved when it starts, and two trainings can be compared.
- **Printed parts:** turn, measure and download the parts in your 3MF and STL files. The files are never changed.

ONNX export and editing parts are not in it yet.

## Start it

You need Linux, [uv](https://docs.astral.sh/uv/) and Node.js 22 or newer.

```bash
cd software/workbench
cp workbench.example.toml workbench.toml   # then check the folders in it
./start.sh
```

Open <http://127.0.0.1:8200>. The first start downloads packages and builds the page.

Try **先試跑** first: it runs 64 environments for 5 iterations with the settings in the form.

## What to know before a long run

- One job runs at a time and the rest wait. The queue does not know about training you started in a terminal; the home page lists what else is using the GPU.
- Each job runs as its own systemd user service, so closing the browser or restarting the workbench does not stop it. If systemd is not available it falls back to a detached process.
- Logging out can end user services. Run `loginctl enable-linger` once if jobs should continue after you log out.
- Stopping a job keeps the checkpoints already saved. Progress since the last one is lost.
- Continuing from a checkpoint fills in the settings of that training. You can change them before starting.
- Testing a checkpoint again keeps its earlier result and recordings until the new test succeeds.
- Only reward weights you change are sent. Weights that a curriculum changes during training cannot be edited here.

## Experiments

An experiment is a folder for the runs that answer one question. Choose one in **實驗** when you start an Isaac Lab training, or type a new name to make it. Everything about a run is then in one place:

```
<experiment>/
├── README.md               question, result, conclusion
├── media/, analysis/       yours to fill
└── <date>_<time>_<name>/   one training: checkpoints, params/, curves
    ├── code/               the code it was trained with
    └── evaluation/         test results and recordings, per checkpoint
```

- The folder is made in Isaac Lab's `logs/rsl_rl`, which can be a link to any other folder. A `_template` folder there is copied for each new experiment.
- A folder is an experiment when it has a `README.md`; its first heading is the title. The others are the folders that Isaac Lab makes for each task, for trainings started in a terminal. To put those into an experiment, add `--experiment_name <name>` to the command.
- A finished run can be moved to another experiment in the file manager. Its tests and code move along, but the page of the job that trained it no longer finds it.
- Names use English letters, digits, `_`, `.` and `-`, because they are part of the run's address. Write a Chinese title in the README.
- **先試跑** puts its runs in `smoke-tests`. mjlab runs cannot be given an experiment.

Versions before January 2027 kept tests and saved code in the state folder. Stop the workbench, make sure nothing is training, and run this once; without `--apply` it only shows the plan. `--experiments` also copies all runs to that folder and turns `logs/rsl_rl` of both engines into links to it. The originals are kept.

```bash
cd backend && uv run python -m workbench.relocate --experiments /path/to/experiments --apply
```

## The page of a run

- The robot plays a recording from the test, so nothing has to be simulated to watch it. A checkpoint that was never tested, or was tested before recording was added, needs **錄下動作** once. On an RTX 5090 that took 16 s in Isaac Lab and 25 s in mjlab.
- Each test records one of its 16 robots: the first that fell, or else the one furthest from its command. A recording ends when the body tilts by 70°, so you see it start to fall, not lie on the floor.
- The score of a moment is what the reward function **on disk at the time of the test** returned, times the weight that the run had at that checkpoint. When a function or its settings have changed since the training, the term is marked, because the score is not the one the training saw. Terms that no longer exist have no score.
- Click a term, its dot or a part of the robot to see what it measures. Only the term under the mouse, or the open one, has a line to the robot. A term about joints, such as 關節位置, numbers them: the list and the robot use the same numbers, and pointing at one lights up the part that it turns. Arrows compare the command (blue) with what the robot did (orange). How high a foot is comes from the shape of its sole; below 4 mm it counts as on the ground.
- The download button at the right end of the timeline saves the recording as a video. The browser plays it once from the start and records what the camera sees, at the chosen speed, so it takes as long as the recording. Panels and labels are left out. Chrome, Edge and Safari make MP4, Firefox makes WebM. Keep the page in front meanwhile. The live simulation has no such button.
- Click in a curve to go to the checkpoint nearest to that iteration.
- Keys: `1` to `5` for the panels, space to play or pause, `Esc` to go back to all terms.
- The parts of the robot come from `[robot] model` in `workbench.toml`, by default the MuJoCo model in `software/training`. Its body names must match those in the recordings.

## The live simulation

- Isaac Lab runs use `backend/src/workbench/isaac/arena.py`, which runs inside Isaac Lab's own environment with one robot. mjlab runs use mjlab's `play` program (for other skills through `mjlab_env/play.py`), which has its own controls in the picture and no pushes or balls.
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

## Rewards, penalties and saved code

- A run's weights and parameters come from the settings file the training wrote itself. For the code on disk, the workbench runs the engine's Python once to read the task's settings (no simulation, no GPU) and repeats that only after a file changed.
- A term counts as a penalty when it lowers the score. That includes positive weights on functions that return a negative number, which the workbench recognises only when the function plainly returns minus something.
- mjlab does not record a run's task. For runs started in a terminal, the task is the one whose code writes to the run's experiment folder. When no task does (the folder was renamed since), the skill in the folder's name decides, and the page says that it is a guess.
- A training can use another checkout of the repository (`git worktree`) than the configured one, such as for skills. The page then names the folder to edit. mjlab: the run's real path tells which checkout it is, or `checkout.txt` in a run that was moved, and the code is read from git at the commit that the run recorded, if nothing was uncommitted. Isaac Lab: `PYTHONPATH` of the training process tells it when the training starts. For runs that were finished before that worked, the page shows the current code of the checkout that has the task and most of the functions the run names.
- Places in the code are found by reading the files, not by running them. A weight that is set in an unusual way, such as in a loop, may not be found.
- What is saved, in `code/` of the run's folder (about 3 MB per mjlab run): your task project (`project` in `workbench.toml`), the engine packages it builds on (`libraries`), the git commit and uncommitted changes of both repositories, the command, and the installed package versions. Meshes, checkpoints, hidden files and files over 2 MB are not saved. Uncommitted changes can hold anything you typed into a tracked file, so look before you share a download.
- A training started here is saved just before it starts. One started in a terminal is saved within seconds of its folder appearing, if the workbench is running; the page lists files that changed in between. Runs older than this feature have settings but no code.
- A copy of the wrong checkout is replaced when the right code can be read from git. Otherwise saved code is never deleted automatically.

## The simulated world

- The 模擬環境 page only shows values; you change them in the code, and the next training uses them. It reads the code on disk. The simulated world of one run is under 設定 on the page of that run.
- The motor's numbers are at the output shaft, so the 1:320 gearbox is already in them. Do not add it again.
- The torque lines are calculated from each motor fit at the chosen voltage and its duty limit, before friction. The data sheet gives only stall torque and no-load speed at 7.4 V, so its line is a straight one between the two.
- A place in the code is shown only when the code there gives exactly the value on the page. Values that come from the engine's own defaults have no place.
- Settings that this page does not know by name are listed under 其他底層設定 by their address in the settings file. Settings about display, files and logging are left out.

### Which run used what

The page of a run shows this at the top and under 設定, where the whole simulated world of that run is listed too. 訓練紀錄 shows the task; the other columns, and the episode length, can be switched on with 欄位. The filter searches all of them. It is read from the run's own `params/env.yaml` by `backend/src/workbench/world.py`; anything the settings do not tell is shown as 未記錄 or –.

- 任務: a plain name. In the list, point at it to see the name in the program. mjlab does not record its task, so its experiment folder is shown instead.
- 模擬環境: whose measurements the motor uses (told by its torque constant and resistance, or by the parameter file), the terrain, and gear play when it is on.
- 訓練框架 (Isaac Lab, mjlab), 模擬軟體 (Newton, MuJoCo, Isaac Sim) and 物理引擎 (MuJoCo Warp, PhysX). Isaac Lab is not Isaac Sim: it can run on Newton without it, as the runs listed so far do.

### Tidying the list of runs

- Click a column's title to sort. Runs without a value come last. The order and the chosen columns are kept in the browser.
- 隱藏 leaves runs out of every list, on every computer, and can be undone under 已隱藏. The files stay where they are.
- 刪除 moves the run's folder to the trash of the PC (`send2trash`), from where the file manager can put it back. The disk space is free only after the trash is emptied. Its tests and saved code are in that folder and go along. A run is refused while a job, a test, the live simulation uses it, while another program writes to it, or when a file in it changed in the last 10 minutes, which covers a training started in a terminal. Tests do not count.
- There is no password: whoever can open the page can also delete.

## The test

The same program, `backend/src/workbench/in_engine/robot_test.py`, runs in Isaac Lab and in mjlab. 320 simulated robots run at the same time for 8 seconds, 16 per test: eight walking commands, and twelve pushes (1, 2 and 3 N for 0.2 seconds, from four sides) while walking forward at 0.2 m/s. The speed error compares each robot's mean velocity after the first second with its command. Results and recordings (about 3 MB per checkpoint) are kept in `evaluation/` of the run's folder. Testing a checkpoint again gives slightly different falls, so do not read much into a difference of one or two robots. The results describe the simulation, not the real robot.

Runs of other skills are tested on the skill instead: 256 robots do it once in the training's environment, without the random pushes. The page shows the share that succeeded, what each part of the skill reached, and recordings of one robot that succeeded and one that failed, or one per way to start. Objects such as the ball are drawn too. What counts as success is defined by the task package, as described below.

The test and the live view run the code of the checkout that the run was trained from. For a finished Isaac Lab run that is the best matching checkout, as described under "Rewards, penalties and saved code". When a task has changed since, an old policy is tested in the new environment and can look like a failure, so give a task that changes a lot a new name.

## Add a skill

A new skill needs no change to the workbench and no restart. In the task package (`software/training-isaaclab`):

1. Write its environment settings and register the task, with a name such as `Replica-Hop-Flat-MicroDuck-HD1910FT`. The second part names the skill. The page lists every registered task whose name fits `task_filter` in `workbench.toml` (default: `HD1910`) within about ten seconds. Then it can be trained, continued, watched, steered and explained like the others.
2. Describe how to test it: one entry in `SKILLS` in the package's `skill_tests.py`, with its title, what to measure and what counts as success. That file explains every key. The page shows the title and the numbers with the names and units given there. Without an entry, the test only tells whether the robot stands at the end.

Isaac Lab tasks may also be in another checkout of the same repository (`git worktree`). The configured checkout is searched first, then the one with the newest commit, and the page names the folder. mjlab writes its runs below the checkout that trains, so there only the configured checkout is used. The old mjlab skill runs are tested with `mjlab_env/known_skills.py`.

## Open it from another computer

```bash
./install-service.sh
```

This keeps the workbench running in the background, also after a restart of the PC, and opens it to your Tailscale devices at `http://<Tailscale IP>:8200/`. It needs no `sudo`. `./install-service.sh --remove` removes the service; run `loginctl disable-linger` too if nothing else needs your services while you are logged out. To try it without the service, run `./start.sh --tailscale`.

The menu of all services on the PC is a program of its own, in [`software/portal`](../portal/README.md). It keeps working when the workbench is stopped, and **切換服務** leads to it. Its README also says how to leave the port out of the address.

## Security

There is no login. Your Tailscale devices, and people you shared the PC with in Tailscale, can start trainings and steer the simulation. Everyone else is refused, including devices on the same local network. Requests from other web sites and under unknown host names are refused too, and the 3D picture passes through the same checks.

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

The rules for colours, text and layout are in `frontend/DESIGN.md`.

For page development, run `./start.sh` and, in a second terminal, `npm run dev` in `frontend/`.

## What has been verified (2026-12-25)

| Check | Result |
| --- | --- |
| Backend tests, page tests, browser test with a stand-in trainer | Pass |
| Curves and comparison with three real Isaac Lab runs (up to 20,000 iterations) | Works |
| Backend speed with generated logs shaped like the real ones (18 runs, 34 curves, up to 20,000 iterations), in a cloud container | First opening of a long run after a restart 2.1 s before, 0.7 s now; page files 1.45 MB before, 0.43 MB now |
| Reading the largest real log (50,000 iterations, 33 curves, 108 MB), in a cloud container, 2027-01-02 | 1.4 s before, 0.07 s now, with exactly the same steps and values; the file alone takes 0.01 s to read. The list of 60 runs without its saved summaries: 10.1 s before, 1.3 s now |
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
| Tests with recording in Isaac Lab and mjlab on the RTX 5090, one real checkpoint each | Works; the Isaac Lab numbers are close to those of the same checkpoint before (3 of 12 pushes differ by one robot) |
| Recorded body positions compared with the joints of the robot model, both engines | Agree within 0.2 mm |
| Pushes and balls started from the page | Commands accepted; how they look on the page **not confirmed** |
| Rewards, penalties and their places for the three real tasks, with the uncommitted reward edits (Isaac Lab and mjlab settings read without a GPU) | Works; every weight equals the one in the code it points to |
| Tests of the Isaac Lab skills with 256 robots, against the skill training's own evaluation with 512 (in brackets) | Hop 99% (100%), backflip 99% (99.6%), front flip 99% (99.0%), kicks 100% (100%), dance 98% standing (97%), first get-up 18% (17%) |
| Tasks found by the workbench on the PC: three walking tasks and nine skills from another worktree, a smoke training of the hop from the page, tests of ten skill runs | Works; the numbers are the same as before the tests moved to the task package |
| A made-up task registered in a copy of the task package | Listed without a restart, tested and played; without an entry in `skill_tests.py` its test only checks standing |
| Live view of hop, backflip, right kick, dance and get-up (Isaac Lab), and of hop, right kick and backflip (mjlab) | Opens in 6-8 s and ran without a crash; pushes and balls work in Isaac Lab |
| Simulation parameters of the real tasks, Isaac Lab flat (Feetech fit) and mjlab rough (Luwu fit), settings read in a cloud container without a GPU | Works; the values and places were checked by reading, not against a motor on a test bench |
| Rewards and real shares of a 20,000-iteration run, and of a run whose reward function was deleted since | Works; the missing function is reported |
| Saving the code of both engines on the PC | Works; 0.05 s each, copies identical to the files |
| Saving a training that was started in a terminal | Tested with made-up runs only |
| `install-service.sh` | **Not run yet** |
| Long runs with thousands of environments | **Not run yet** |
| Jobs continuing after you log out | **Not run yet** |

Known limits: of the trunk only a plate at the back collides, so balls sink into the shell before they bounce, and a light ball at 8 m/s can pass partly through. The view simulates on the CPU, at 0.98 times real speed on average while other programs filled the GPU (0.36 times on the GPU); several visitors at once, and watching a training this way, have not been tried since that change. The red line of a push stays where the push started.
