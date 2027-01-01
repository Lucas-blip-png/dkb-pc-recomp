# Playing from start to finish

What has been checked of the whole game, and how. "OK" here means less than "finished by hand": read the first section.

## How it was tested

Each stage marked below was started by pointing a save at it (`tools/save_warp.py`) and letting it run for 55 to 80
seconds of game time, of which 20 to 30 are in the stage. 1.0.0 (but for its cutscene stages), and the layers and more
than half of the rest on 3.2.0, ran the 0.7.4 package installed over 0.7.3; the others ran the same game code from a
local build a few hours earlier. "OK" means that the stage loaded, drew and was still running at the end, and its last
picture was looked at. Nobody played it: a door that does not open or a
boss that cannot be beaten would not show.

In the battles DK stands still while the enemies attack, so some of them ended on the "try again" screen; those were run
again with pictures taken during the fight.

Two things this cannot reach:

- **Cutscene stages** (`Demo...`: the opening, the boss introductions, the ending). Started from a save, the game stops
  with an access violation in its own code, at the same place in each one tried, on both versions: they have no player
  to place. Played normally they start from a layer, and players have seen them (below).
- **Parts of a layer** (`...Step00`, `...Prefab...`), which the game loads inside a layer.

## Finished by players

| Who | Game | DKB Recomp | What they said |
|---|---|---|---|
| @SyncNero (#533) | 1.0.0 | 0.5.5 | Finished the game, after the Groove Layer's missing soil was fixed in that release |
| @infinite99ks (#657) | 3.2.0 | 0.5.7 | Finished the game |
| @BonsoelKobra (#574) | 3.2.0 | 0.5.1 | Finished the game with some crashes at short cutscenes, then played the Bananza rehearsals |
| @supermahdi-enjoyer (#518) | 3.2.0 | 0.5.1, 0.5.2 | Reached the credits; King K. Rool's third phase and New Donk City were slow, fixed since; the credits dropped frames |
| Angel (Discord, 20 December 2026) | not said | not said | Finished the game; the characters looked doubled when changing outfits, very likely the wardrobe bug fixed in 0.7.4 |
| @OmarGaber4445 (#3) | not said | not said | At the last boss without a crash |

Nobody has reported a full run on a 0.7.x version by name yet. If you finish the game, please say so in an issue, with
your version: it is what 1.0.0 of this project waits for.

## Layers, in story order

| Layer | 1.0.0 | 3.2.0 |
|---|---|---|
| Ingot Isle, the island (`UnderLevelStage`) | OK | OK |
| Ingot Isle, the cave (`GroundLevelStage`) | OK | OK |
| Lagoon Layer (`LakeLevelStage`) | OK | OK |
| Hilltop Layer (`HillLevelStage`) | OK | OK |
| Canyon Layer (`WildLevelStage`) | OK | OK |
| The Divide (`BranchLevelStage`) | OK | OK |
| Freezer Layer (`IceLevelStage`) | OK | OK |
| Forest Layer (`ForestLevelStage`) | OK | OK |
| The Junction (`FortLevelStage`) | OK | OK |
| Resort Layer (`ResortLevelStage`) | OK | OK |
| Tempest Layer (`StormLevelStage`) | OK | OK |
| Landfill Layer (`ArenaLevelStage`) | OK | OK |
| Racing Layer (`RaceLevelStage`) | OK | OK |
| Radiance Layer (`DesertLevelStage`) | OK | OK |
| Groove Layer (`SoundLevelStage`) | OK | OK |
| Feast Layer (`MeltLevelStage`) | OK | OK |
| Forbidden Layer (`KeepOutLevelStage`) | OK | OK |
| Planet Core (`CoreLevelStage`) | OK | OK |
| The way back up (golden tower) (`TowerLevelStage`) | OK | OK |
| New Donk City, the last fight (`CityLevelStage`) | OK | OK |

The last stretch, a bit further: on the golden tower the first fight with King K. Rool starts and he beats a DK who
stands still, again and again for five minutes, with the restart working each time (3.2.0). New Donk City plays its
opening scene.

Long play: 45 minutes without a stop of scripted walking, digging, driving and fighting on the Hilltop Layer (3.2.0,
0.7.4 package, RenHDrum on without a controller), 59.9 fps on average on a Ryzen 7 5700X and an RTX 5060 Ti.

## Falls between layers, and the credits

| Fall | 1.0.0 | 3.2.0 |
|---|---|---|
| `IntervalArenaRaceStage` | OK | OK |
| `IntervalBranchForestStage` | OK | OK |
| `IntervalBranchIceStage` | OK | OK |
| `IntervalDesertMeltStage` | OK | OK |
| `IntervalDesertSoundStage` | OK | OK |
| `IntervalForestFortStage` | OK | OK |
| `IntervalFortResortStage` | OK | OK |
| `IntervalHillWildStage` | OK | OK |
| `IntervalIceFortStage` | OK | OK |
| `IntervalKeepOutCoreStage` | OK | OK |
| `IntervalLakeHillStage` | OK | OK |
| `IntervalMeltKeepOutStage` | OK | OK |
| `IntervalRaceDesertStage` | OK | OK |
| `IntervalResortStormStage` | OK | OK |
| `IntervalSkyDivingBossStage` | OK | OK |
| `IntervalStaffrollReverseStage` | OK | OK |
| `IntervalStaffrollStage` | OK | OK |
| `IntervalStormArenaStage` | OK | OK |
| `IntervalWildBranchStage` | OK | OK |

## Bananza tutorials and rehearsals

| Stage | 1.0.0 | 3.2.0 |
|---|---|---|
| `CoreTrialStage` | OK | OK |
| `DesertTrialStage` | OK | OK |
| `DesertTutorialStage` | OK | OK |
| `ForestTrialStage` | OK | OK |
| `ForestTutorialStage` | OK | OK |
| `IceTrialStage` | OK | OK |
| `IceTutorialStage` | OK | OK |
| `LakeTrialStage` | OK | OK |
| `LakeTutorialStage` | OK | OK |
| `StormTrialStage` | OK | OK |
| `StormTutorialStage` | OK | OK |

## Boss and battle rushes

| Stage | 1.0.0 | 3.2.0 |
|---|---|---|
| `RushBossStage` | OK | OK |
| `RushVersusStage` | OK | OK |

## Everything else

| Group | 1.0.0 | 3.2.0 |
|---|---|---|
| Challenge ruins | 3 of 52 OK, 49 not tested | 52 of 52 OK |
| Battles | not tested | 59 of 59 OK |
| Bonus rooms | not tested | 6 of 6 OK |
| Parts of a layer, not stages of their own | not tested | 0 of 4 OK; stopped: `DesertLevelF2Step00`, `StormLevelF1Step00`, `StormLevelPrefabGateBack`, `StormLevelPrefabGateFront` |
| Cutscene stages | 0 of 59 OK, 55 not tested; stopped: `DemoClearDonkey`, `DemoEnding`, `DemoKingKRoolAppear`, `DemoVoidLv1BattleStart` | 0 of 59 OK, 55 not tested; stopped: `DemoClearDonkey`, `DemoEnding`, `DemoKingKRoolAppear`, `DemoVoidLv1BattleStart` |

## Not tested

- On 1.0.0: the battles, the bonus rooms and most challenge ruins. On both versions: 55 of the 59 cutscene stages.
- Each boss fight from start to end, and the cutscenes around it.
- The story's events in order: doors, conversations and unlocks that need the state of a played save.
- Two players, and Emerald Rush beyond its entrance and one challenge.
