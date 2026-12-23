# duck-sim, Feetech version

Pollen's [`duck-sim`](https://github.com/pollen-robotics/microduck/blob/main/docs/robot/simulation.md)
runs the real `robotd` on a PC against a MuJoCo body. This directory swaps that body's servos and
weight for the HD-1910 build. Neither upstream repo is modified.

| | Official body | This one |
|---|---|---|
| Servo | MuJoCo position actuator with XL330 constants | BAM m6 model of the HD-1910: voltage limit, back-EMF, load-dependent friction |
| Stiffness | daemon gain 200 | servo P=5 at gain 200, scaled in proportion |
| Mass | 0.737 kg | 0.820 kg (an estimate; weigh your robot) |
| Battery | constant 7.4 V | sags with load, and `robotctl health` shows it |
| Reported current | placeholder | motor torque / fitted torque constant |

## Use

Needs Linux, `git`, `curl`, `python3`, [`uv`](https://docs.astral.sh/uv/) and Rust's `cargo`. No GPU.
Setup downloads PyTorch among other things, so allow about 12 GB of disk.

```sh
cd software/duck-sim-feetech
./duck-sim-ft setup          # once; clones into the gitignored upstream/duck-sim/
./duck-sim-ft                # a window opens and the duck should stand up
./duck-sim-ft drive 0.3 0    # walk forward for 8 s (vx, vyaw)
./duck-sim-ft down
```

Every other `duck-sim` subcommand works the same way (`status`, `ctl health`, `monitor`, `log`, `simlog`).

To run your own policy, trained with `software/training` and exported to ONNX (61 inputs, 14 outputs):

```sh
./duck-sim-ft ctl policy load walk /absolute/path/to/policy.onnx
./duck-sim-ft ctl policy reset walk
```

`robotd` multiplies walking actions by 0.9 by default, while the HD-1910 tasks train at 1.0.

## Simulation results

2026-12-23, official policy set v12, headless, one 8 s run each, so small differences mean nothing.
Simulation only.

| Body | Stands | `drive 0.15 0` | `drive 0.3 0` | `drive 0 1.0` |
|---|---|---|---|---|
| Official XL330 | yes | 1 cm | 116 cm | 210° |
| HD-1910, `luwu` | yes | 0 cm | 110 cm | 221° |
| HD-1910, `feetech` | yes | 1 cm | 85 cm, drifting 69° | 241° |

The official walking policy ignores 0.15 m/s on every body, the official one included, and
0.15 is `drive`'s default. Use 0.3.

## Settings

| Variable | Default | |
|---|---|---|
| `MICRODUCK_HD1910_MASS_KG` | `0.820` | Total mass; the same variable training uses |
| `DUCK_SIM_FT_FIT` | `luwu` | Servo parameters: `luwu` (used by `software/training`) or `feetech` (the manufacturer's) |
| `DUCK_SIM_FT_KP` | `5` | Servo P at daemon gain 200 |
| `DUCK_SIM_FT_VIN` | `7.4` | Battery voltage at no load |
| `DUCK_SIM_FT_SAG` | `0.2` | Volts lost per N·m of summed motor torque |

Settings are read when the simulator starts, so run `./duck-sim-ft` again after changing one. The
official `DUCK_SIM_*` variables still apply, except `DUCK_SIM_RL`. State lives in
`~/.cache/duck-sim-ft`.

## What it does not cover

- The Feetech bus driver, servo registers (including D) and the I²C IMU. `--sim` replaces everything
  below the control loop. The daemon is the official one, not the Feetech fork on the robot.
- Command latency of the real bus and servos.
- Geometry and joint backlash, which are still the official robot's.
- Neither servo fit has been checked against this robot's hardware.

## Tests

```sh
../../upstream/duck-sim/microduck_rl/.venv/bin/python -m unittest discover -s tests -v
```
