# Experimental Bananza frame timing

Bananza 1.0.0 can adjust game timing to measured frame duration. This is
experimental and off by default. In **Display → Frame rate**, enable **Allow higher frame rates**
and restart once. The same setting is `DKB_REALTIME=1`
in the environment, or `realtime = 1` in `dkb.ini`.
With it enabled, the frame rate limit, including **Monitor refresh**,
applies cap changes without restarting. The default cap remains 60 FPS. TotK
retains its existing on-by-default timing setting.
No new frame-rate choices are added. Numeric caps in configuration accept 30
through 360; this is an experimental range,
not a claim that all rates or scenes have been validated.

The host measures presentation intervals using a five-frame average.
The Bananza controller receives a rounded FPS value, while seven clock producers
receive the precise floating-point step. Their existing pause, time-scale and
seconds-conversion logic remains in place. The maximum step is 1/15 second;
long stalls can still slow simulation. No rendering interpolation or frame
generation is added. CPU and GPU performance determine the achievable rate.

With the real-time step the pacer holds Bananza to 120 FPS at most, whatever the
limit (`DKB_REALTIME_MAX_FPS`, default 120; `0` lifts the ceiling, any other
value from 30 sets it). Issue #411 reports a 3.2.0 Emerald Rush crash in the
draw-record merge job (`main+0xa68f80`) above 120 FPS and successful runs at
120 FPS or with a fixed 1/60 s step. Its cause is still unknown.
The default minimum dynamic step is 1/120 s. If a late present catches up and
its five-frame average falls below the minimum, the simulation advances by
the minimum and deducts the extra time from later, longer steps. With the
ceiling off the simulation uses the display average directly. The fixed-step
diagnostic still uses 1/60 s.

The controller's `+0x40` field is its chosen present interval: the native path
stores it at `1eadec`, computes `60 / interval`, and passes it through `1ead2c`
to `1eaed0`. Keep that interval unchanged, including values above 1; the host's
`runtime/nvn_api_obj.c` `present_period` already uses the selected cap when
real-time timing is enabled. No scene-specific interval policy is assumed.
At the rate hook `1ead24`, `x8` is dead: the next call at `1ead28` targets
`1eaf30`, whose first instruction overwrites `w8` before any read of `x8`.

## Validation

- Patch generation checks all original instruction words against base 1.0.0.
- `python tests/dkb_frame_rate_test.py --cc <clang>` checks the lifted replacement
  instructions on synthetic registers, stack and controller memory, including
  fractional rates and preserved present intervals 1 through 4, at O0 and O2:
  12,456 cases per build, zero failures.
- A local Unicorn check independently executes all eight replacement sequences
  at twelve rates: 96 cases, zero failures.
- Review revision, Windows, Ryzen 7 9800X3D, RTX 5090, 240 Hz display:
  a 60-second save-load and scripted cave run with no timing opt-in exited
  successfully; the log confirmed `realtime off` and original game timing.
- A 72-second opt-in run switched 60 → 120 → 240 → 30 → 45 → 60 → Monitor refresh
  (239.984 Hz) → 60 through the live settings API without restarting and exited
  successfully. At the 240 cap, short cave samples achieved about 184–193 FPS;
  settled simulation/wall-time ratios there were 0.996–1.002. The native present
  interval remained 1 in this run; preservation of values 2–4 is covered by the
  synthetic test, not a cutscene playtest.
- Targets were tested through 240 FPS to match the available display; higher
  rates were not validated. Gameplay remains performance-limited: the tester
  reports difficulty sustaining above approximately 120 FPS on this system.
  The short automated observations above do not establish a performance gain.
- The clean player build passes `--selftest` and `--probe-cfg`.

This is not fully qualified arbitrary-frame-rate support. Earlier prototype
tests measured about 139.6 degrees at 60 FPS and 147.5 degrees at higher FPS
for a one-second full-stick camera turn. This discrepancy remains unresolved;
input sampling and the camera's frame-based smoothing need
further isolation. Jumping and movement were exercised, but jump trajectories,
destruction physics, cutscenes, audio synchronization and long-session stability
have not been established equivalent across rates. No test establishes sustained
240 FPS gameplay in the cave.

## Related work

[Bananza PR #80](https://github.com/Lucas-blip-png/dkb-pc-recomp/pull/80) is an
existing proposal for smoothing simulation at 10–60 FPS. Its controller location
helped locate the original timing path; this experiment uses the repository's
switchable patch table and precise host clock instead of modifying NSO loading.
No implementation code from that PR was copied.

[TotK's frame timing](https://github.com/valentderah/totk-pc-recomp/blob/main/runtime/frame_rate.c)
provides the inherited host pacer. Its current upstream implementation documents
physics failures with steps shorter than 1/240 second. Those TotK-specific limits
are a reference for testing, not evidence of Bananza's safe limits.
- macOS, M4 Max, MoltenVK, default timing (`realtime off`, 60 FPS cap), geometry fallback on, a 320-second
  scripted run from mode select through the intro and the tutorial into the first level's mining tunnel, three runs.
  Per minute: 55.3–55.5 FPS mean with 4 frames over 100 ms (the intro loads; worst frame 19, 1.28 s, before the first
  picture), then 51.9–52.0 and 44.9 FPS (the tutorial and the mine, 1% low about 23 FPS, 350 and 670 frames over
  25 ms), then 60.0 FPS (1% low 46) for the rest. Shader and pipeline prewarm: 0 frames with shader translation, the
  757 stored pipelines built in 211 ms before the guest starts. In the slow minutes the replay waits on guest reads
  of GPU-written storage (`vk: guest reads of GPU-written storage`, about 3,500 waits a 1,800 frames, 2.2–4.8 s
  waited); that is the cost to remove next. One of the three runs lost the Metal device at frame 12225
  (`vkWaitSemaphores` -4, no fault report on MoltenVK); the same script ran to the end twice with the fallback on
  and once with it off, and the cause is not known yet.
- macOS, M4 Max, MoltenVK 1.4.2, live play under random input (`build/runs/liveloop.sh`, not scripted), 2026-12-02.
  With `DKB_WB_AHEAD=1` and the default replay threads (launch 59, 5.5 minutes): 56 two-second windows, mean
  55.0 FPS, 6 under 55 and 5 under 45 (the loads); GPU 10.1 ms a frame on average, 4 of 112 windows over 16.7 ms.
  With the lost-device diagnostics (`DKB_CRUMB_SPLIT=3 DKB_REPLAY_THREADS=0 DKB_VK_LABELS=1 MVK_CONFIG_DEBUG=1`)
  dense play ran at 30–43 FPS: those numbers measure the diagnostics, not the game. The guest reads of GPU-written
  storage waited 3.2–4.5 ms a frame without `DKB_WB_AHEAD`. Each geometry-fallback draw costs 18–24 us of replay
  (4–5 us for an ordinary draw) and ends the render pass twice, 150–450 of them a frame in dense areas: batching
  them is the next cost to remove. With `DKB_SHADOW=1` the mirror prologues held the frame to about 15 FPS.
  The Metal device was lost every 1.5–9 minutes with imported guest memory; one `DKB_SHADOW=1` launch ran 17.7
  minutes without a loss. That is the open bug, not a frame-rate result.
- macOS, M4 Max, MoltenVK 1.4.2, default settings, the scripted random walk from the save into the first level
  (`build/runs/perfrun.sh`), 2026-12-03, two-second windows. With the terrain's depth pass drawn as a third pass per
  geometry draw and the render pass ended twice for each (launch 143): 28 FPS in play, 22-29 ms of GPU a frame. With
  runs of geometry draws sharing one end of the pass (`DKB_GS_BATCH`, launch 144, live play): 58.2 FPS, 1 of 34
  windows under 45, 8.0 ms of GPU; over the last 19.7 s a mean of 59.6 FPS and a 1% low of 55.6. Launch 145 (17
  minutes of play): 207 windows, mean 57.8, 2 under 45 (game-thread stalls of 0.6 and 1.0 s, one after a save
  commit). Launch 146 (19 minutes): 544 windows, mean 57.8, 5 under 45. The frame is held back by pacing, not by the
  GPU, in most windows (pacing 25-48% of the render thread). The frames that took 105-130 ms every 600 frames are
  the shots `perfrun.sh` takes (`DKB_SHOTS`), not play. Not frame rate but noted here: launch 145 showed no frame
  for 385 s, one guest thread in the acquire's pacing sleep (`nvn_api_obj.c` nvnWindowAcquireTexture) the whole time,
  and launch 146 waited 44 s on the first build of compute stage 97b80484e9527d5e.
- Same machine and walk, 2026-12-04, with the compute build fixes (docs/maxwell.md, "Compute shader build time").
  Launches 154 and 155 (warm Metal cache) and 156 (cold, `DKB_SPV_COLD`), 19 minutes of play each: 576-578 windows,
  mean 58.9, 58.9 and 59.0 FPS, no window under 45, no frame interval over 267 ms. The game-thread stalls of 0.6-1.0 s
  and the 385 s freeze of launch 145 did not come back in those 57 minutes or in launches 149-153. The stalls' cause is
  not known. The freeze was the macOS host sleep (`platform/darwin.c` plat_sleep_ns) reading the clock twice: a
  thread preempted between the test and the computation of the time left got the difference wrapped to about 2^64 ns
  and slept until a debugger attach at 20:45:02-20:45:31 interrupted it (system log), the frames resuming at 20:45:25.
  The loop now reads the clock once a pass; `tests/plat_sleep_test.py` makes the preemption with a clock that jumps,
  and the sleep came back 1003 ms late (only through the sleep watch) before the fix and on time after it.
- Same machine and walk, 2026-12-04, three changes on the replay thread, 19 minutes of play each. Replay time per
  frame at equal draw counts (6,000-7,000 draws) from `DKB_TRACE=perf`:
  - Launch 160 (before): 11.6 and 13.0 ms, mean 57.2 FPS.
  - Launch 163, the recorder woken once per sleep and spinning 100 us (`vk_rec.c` wake_once, `DKB_REC_SPIN_US`): the
    replay had made 94,000 wake system calls a second for 14,000 recorder sleeps, about 7% of the thread in the
    samples; 10,800 after. 11.0 and 11.7 ms, mean 58.9.
  - Launch 167, frozen texture regions on macOS (docs/building.md, "Memory"): the storage hashing fell from 1.6 to
    0.35 ms a frame. 9.0 and 9.45 ms, mean 59.3.
  - Launch 169, the series shots written by their own thread: the 100 ms hitch every 600 frames, which most windows
    under 57 FPS held, is gone. 584 windows, mean 59.6 FPS, none under 45; the 8 windows with a frame over 50 ms are
    scene loads (the GPU busy 0.3 ms a frame).
  In the remaining windows under 57 FPS (7,000-8,000 draws) the presenting thread spent its frame in
  nvnQueueSubmitCommands (`DKB_HOSTFN_TIME=1`). The samples put a third of that thread's running time in
  vkQueueSubmit: MoltenVK encodes the Metal command buffer there, on the submitting thread, unless its submits are
  asynchronous.
  - Launch 171, asynchronous MoltenVK submits by default (`vk_device.c` create_instance,
    `MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS=0`): replay 6.5 and 6.9 ms at 6,000-7,000 draws, every draw bin at 60 FPS
    with about half the frame left to pacing, 587 windows, mean 59.9 FPS, 2 windows under 57, no GPU recovery. The
    game's main thread waits longer for upload batches inside nvnSyncWait (1.9 to 7.8 ms a frame in launch 170),
    since a batch queues behind the encoding; that thread was waiting for the GPU there anyway, and the frame rate
    did not drop.
