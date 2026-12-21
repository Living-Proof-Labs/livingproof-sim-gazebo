# Start here

Living Proof Labs' Gazebo slice runs native Gazebo Harmonic physics for the probe sphere and closed-loop MuJoCo XML (MJCF) robot trials. It records measured positions and can capture a finite headless camera frame. This engine evidence does not establish a robot capability result or safety certification.

On Ubuntu 24.04 `amd64` or `arm64` with Gazebo Harmonic and this package installed, run the standalone command-line tool for the built-in falling-sphere world:

```sh
livingproof-sim-gazebo --steps 1000 --timeout 180 --output artifacts/trajectory.json --render-output artifacts/frame.png
```

The camera path uses OGRE2, EGL, and software rendering. Physics alone does not require a graphics context. A runner can load it by name as the `gazebo` simulator for probe-sphere and closed-loop robot trials; see [Use as a simulator](simulator.md). A caller can pass a world spec for this engine to build; see [World realization](world-realization.md). Manual, non-blocking robot scenario verification runs (`scenarios.yml`) are published at [Gazebo scenario verification reports](scenarios/) from default-branch dispatches and under `pr/<number>/scenarios/` on open pull request previews (either target shows a short unavailable message until a matching unexpired dispatch exists). See the [command reference](command.md), [distribution and verification](verification.md), and [MuJoCo manual](https://docs.livingprooflabs.com/livingproof-sim-mujoco/).

## First run from source

Clone this repository, install Docker and Task 3.54.0 on the host, then run
`task setup` and `task test`. The prepared container uses the pinned native engine
and dependencies. A successful run writes individual JUnit results, trajectory JSON
and a finite camera PNG under `artifacts/`; inspect those outputs before drawing
conclusions. See [contributor tasks](tasks.md) for prepared-container commands and
[verification](verification.md) for platform and rendering limits.
