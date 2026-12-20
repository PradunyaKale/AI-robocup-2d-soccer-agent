# Assignment 3 · RoboCup 2D Soccer Agent

`Agent1` in [`src/student/agent.py`](src/student/agent.py) evaluates passes, shots, and dribbles with Monte Carlo rollouts. Off the ball, the players assign pressing, covering, and support roles from the shared match state. The harness runs 5-a-side matches and produces replay files and decision traces.

The simulator harness comes from the [course PY2D fork](https://github.com/TheAbry/COL333-Assignment-3-py2d-fork), based on [CLSFramework/py2d](https://github.com/CLSFramework/py2d). The bundled [Gibbs replay viewer](gibbs/README.md) has its own [license](gibbs/LICENSE).

## Problem statement

Refer to the original Assignment 3 handout distributed in the course materials. For the starter framework’s agent interface and the match configuration used here, see [the student interface](src/student/interface.py) and [base.conf](base.conf).

## Methodology

- **On the ball.** The agent generates candidate shots, passes, dribbles, and holds. It first screens candidates with deterministic rollouts, then uses successive halving to spend more simulations on the strongest candidates. The noisy rollouts account for kick variation and uncertain interceptions. The evaluation favors goal opportunities and field position while penalizing turnovers.
- **Off the ball.** Each player computes the same team plan from the shared match state. Estimated interception times decide who pursues the ball and whether to attack or defend. The remaining players take support, pressing, covering, or marking roles. A preference for keeping the previous role reduces unnecessary switching.
- **Time management.** On-ball search allocates time from the remaining match budget and keeps a best-so-far action ready when the decision deadline approaches.

## Match demo

![RoboCup 2D replay excerpt from the recorded MINE versus FULL match](docs/media/robocup-match.gif)

A short excerpt from the recorded 5-a-side match between `MINE` (`Agent1`) and the `FULL` reference team.

## Setup

Run the commands from the repository root, `A3/py2d` in the assignment workspace. Use Python 3.11 and x86-64 Linux with glibc 2.29 or newer, or an Apple Silicon Mac. On Windows, open Ubuntu in WSL. If the `ai-a3` environment and the binaries are already installed, activate the environment and start with `python a3.py doctor`.

```bash
conda create -n ai-a3 python=3.11 -y
conda activate ai-a3
python -m pip install -r requirements.txt
```

### Linux and WSL

Install `curl` and `wget` if your distribution lacks them. On a fresh checkout, download the simulator and proxies, then extract the AppImages so they work without FUSE. The download scripts replace their local binary directories when rerun.

```bash
(
    set -e
    cd scripts
    bash download-rcssserver.sh
    bash download-proxy.sh
    (cd rcssserver && ./rcssserver --appimage-extract >/dev/null)
    cd proxy
    for binary in sample_player sample_coach sample_trainer; do
        chmod +x "$binary"
        mkdir -p "extract_$binary"
        (cd "extract_$binary" && "../$binary" --appimage-extract >/dev/null)
        mv "$binary" "$binary.AppImage"
        ln -s "extract_$binary/squashfs-root/AppRun" "$binary"
    done
)
```

If AppImage extraction or the symbolic links fail on a Windows-mounted drive, clone the repository under your Ubuntu home directory and run the Linux setup there.

### Apple Silicon macOS

With `curl` and `wget` installed, run the macOS download script.

```bash
(cd scripts && bash download-binaries-macos.sh)
```

### Generate gRPC stubs and run a match

```bash
bash generate.sh
python a3.py doctor
python a3.py match MINE FULL --left :Agent1 --right full --half 15 --stamp github-demo \
    --override server::connect_wait=150 --override server::kick_off_wait=180
```

`--half 15` makes a short demo. Omit it for a match using the configured half length. The wait overrides give the teams time to connect before kickoff and keep the harness from ending the run while the replay log is still idle. Use a new `--stamp` for each run you want to keep. The terminal reports the final score and log filename. Match logs land in `logs/`, with run output and traces under `runlogs/`.

## Watch and inspect the match

```bash
python a3.py why --match github-demo --team MINE
python a3.py watch --host 127.0.0.1 --port 8080
```

Open [the replay index](http://localhost:8080/) in your browser. Select the replay for your match, then play or scrub to an in-game moment. If you are using WSL, open the same URL in your Windows browser. Stop the viewer with `Ctrl+C`.
