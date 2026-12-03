# CleanScan

Food-hygiene monitoring on a kitchen's existing CCTV. Person detection and tracking, zero-shot vision-language checks and an explainable rules engine run on-site. CleanScan checks the staff for hand-washing, hairnets and gloves, and the kitchen itself for a sink left with dishes or food scraps, a full bin and a cutting board used for the wrong food. Violations reach the manager as Telegram photo alerts, and every run produces a report for review. A setup page finds the cameras on the network and the sinks and bins in their picture, so a kitchen starts without editing a file.

![CleanScan flagging food prep without a head covering in a café kitchen](docs/kitchen_cafe_wide.gif)

<sub>Stock clip showing two of the eight checks listed below. Yellow: food-prep zone. The two people with uncovered hair are flagged for head covering, and the man in a cap passes that check. Everyone at the counter is flagged for starting prep without a recorded hand-wash, since nobody washes on camera. Faces are pixelated by CleanScan itself, not in editing.</sub>

## Problem

Kyrgyzstan registered [232 food poisonings in 2025, affecting 580 people](https://24.kg/english/358387_Nearly_600_people_suffered_from_food_poisoning_in_Kyrgyzstan_in_2025/). On 31 October 2025, [84 people, 80 of them children, were poisoned at a single Bishkek school](https://timesca.com/bishkek-city-hall-tightens-school-meal-oversight-after-mass-food-poisoning/). In Bishkek, public catering caused [54.4% of registered food poisonings from 2013 to 2023](https://doi.org/10.24969/hvt.2024.485). CleanScan watches a kitchen's existing cameras for the everyday hygiene mistakes that lead to food poisoning.

## What it detects

| Check | Signal | Alert rule | Measured ([ml/EVAL.md](ml/EVAL.md)) |
|-------|--------|------------|-------------------------------------|
| Hand-wash | Hands band of a tracked person inside the hand-wash sink zone | Counted after ≥ 20 s (FDA Food Code: at least 20 s) | Recorded in the demo sink clip (threshold 5 s for the 8 s clip) |
| No hand-wash before prep | Person preparing food with no wash since first seen | After 5 min, on cameras that see the hand-wash sink | 8 alerts in the 3 demo kitchens, where no one washes on camera |
| Hand-wash frequency | Time since the person's last wash | Kitchen policy, e.g. every 30 min; report gives washes per staff-hour | Unit-tested |
| Hairnet or cap | SigLIP 2 zero-shot on the head crop | Bare head for 5 min while preparing food | 86% accuracy, 80% recall, 1/78 false alarms (269 CCTV crops) |
| Gloves | SigLIP 2 zero-shot on the hands crop, with a "can't tell" class | Bare hands for 5 min while preparing food | 82% accuracy, 9/12 caught, 4/28 false alarms (40 photos) |
| Sink not cleared | SigLIP 2 zero-shot on the sink zone or whole frame | Dishes or food left for 5 min | 93% accuracy, 9/11 caught, 1/33 false alarms (44 photos) |
| Bin full | SigLIP 2 zero-shot on the bin zone or whole frame | Full for 5 min | Kitchen bins 78/78 frames; outdoor bins of a research set 5/19 |
| Cross-contamination | SigLIP 2 zero-shot: board colour and the food on it, in a board zone or whole frame | Learns each board colour's food on first use and remembers it across runs; alerts when that board is used across raw (meat, poultry, fish) and ready-to-eat food for 10 s | Board colour 54/59, raw vs. ready-to-eat 50/54 with 0 cross-group errors (59 photos) |

Every timer is a per-camera setting. The demo configs cut the 5-minute person timers to 2 s, because the stock clips last 6–10 s.

The other three demo clips, as `make demo` draws them:

| Restaurant kitchen | Bakery prep line |
|---|---|
| ![Two cooks flagged in a restaurant kitchen](docs/kitchen_chefs_wide.gif) | ![Two bakers flagged at a bakery counter](docs/kitchen_team_prep.gif) |
| Both cooks are flagged for starting prep without a recorded hand-wash. The cook bent over the counter is also flagged for head covering; the chef's backwards cap passes. | Both bakers at the counter are flagged for starting prep without a recorded hand-wash and for having no head covering. |

![Hand-wash recorded at the staff sink](docs/sink_handwash.gif)

<sub>The hand-wash is recorded once the hands have stayed in the sink zone long enough (5 s in this 8 s clip). The pixelated band at the top is the woman's face, which is mostly above the picture.</sub>

## Setup

`cleanscan-edge setup` opens a page on the kitchen's computer that sets up alerts and a camera in four steps:

1. **Alerts.** The owner pastes a bot token from @BotFather and picks their chat from the bot's recent messages. The page writes `.env`.
2. **Camera.** An ONVIF WS-Discovery probe lists the cameras on the local network. With the camera's password, the page asks the camera for its stream address (ONVIF GetStreamUri, signed with a WS-Security digest and corrected for the camera's clock), choosing the profile closest to 1280 px wide. Cameras without ONVIF are tried on the standard RTSP paths of Hikvision, Dahua, Reolink and TP-Link.
3. **Zones.** [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), an open-vocabulary detector, numbers the sinks and bins in a still from the camera. The owner picks the hand-wash sink and the bins to watch, because only the owner knows which sink is for hands and which for dishes. A sink or bin the detector missed takes one tap: CleanScan uses the best box OWLv2 saw under it, or a square around the tap. The whole picture counts as the food-prep area.
4. **Checks.** Head covering, sink and bin checks start switched on; gloves and colour-coded boards are opt-in. After the owner picks a hand-wash schedule, the page saves `cameras/<name>.yaml`, which `cleanscan-edge run --config` monitors.

Hand-wash rules run only on a camera that sees the hand-wash sink, since no other camera can tell whether anyone washed.

## System

```mermaid
flowchart LR
    SRC[RTSP · video file<br/>browser camera] --> ING[Frame sampler<br/>5 fps]
    ING --> DET[RT-DETRv2-R18<br/>person detector]
    DET --> TRK[ByteTrack-style<br/>tracker]
    TRK --> PER[Head / hands crops<br/>SigLIP 2 zero-shot]
    ING --> ZON[Sink / bin / board crops<br/>SigLIP 2 zero-shot]
    TRK --> RUL[Rules engine<br/>zones · timers · cool-downs]
    PER --> RUL
    ZON --> RUL
    RUL --> OUT[Pixelated alert photos<br/>JSONL log · HTML report]
    RUL --> TG[Telegram alert]
    TG -->|Resolved / False alarm| FB[feedback.jsonl<br/>labels]
```

1. **Ingest.** OpenCV reads files and RTSP streams and samples them at 5 fps. For live tests, `cleanscan-edge webcam` serves a local page that captures the camera with `getUserMedia` and posts JPEG frames to the pipeline, so the video never leaves the machine.
2. **Detection.** [RT-DETRv2-R18](https://huggingface.co/PekingU/rtdetr_v2_r18vd), person class only, at confidence ≥ 0.25.
3. **Tracking.** A ByteTrack-style tracker written for this project ([tracking.py](edge/src/cleanscan_edge/tracking.py)):
   - suppresses duplicate and contained boxes;
   - matches in two stages: detections ≥ 0.5 can start tracks, while weaker ones (0.25–0.5) only extend existing tracks;
   - rejoins tracks lost for up to 3 s by size and position;
   - reports a track only after 3 hits.

   On the demo clips it gives 12 identities for 11 real people, against 19 with plain IoU matching.
4. **Zero-shot checks.** One [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) model serves every check; prompt embeddings are computed once. Each check is a prompt ensemble with a softmax over "bad", "good" and optional "can't tell" groups (for example "a person seen from behind" for gloves), and P(bad) ≥ 0.5 flags the crop.
   - The head crop is the top 22% of the person box. The hands crop is the 35–85% band, or everything below the head when the person is cut off by the frame.
   - Sink and bin zones are skipped while people cover more than 30% of them.
   - Without a sink or bin zone, the whole frame is classified as sink, bin or other ("auto mode", for a handheld camera).
   - Cutting boards: the board colour is asked jointly with the food ("chopped vegetables on a white plastic cutting board", 8 colours × 7 foods + empty), so the food's own colour is not read as the board's (54/59 colours correct, against 46/59 with colour prompts alone).
   - Decisions are majority-voted over the last 5 checks per track or zone. Person checks run every 3rd frame and zone checks every 5th.
5. **Rules.** Zones are per-camera polygons in YAML, written by `cleanscan-edge setup` ([configs/](configs/) has examples). A person counts as in a zone when at least 25% of their hands band overlaps it, computed in O(1) per box with an integral image. A violation must persist before it alerts, and repeats only after a per-person or per-zone cool-down (10 min by default). Every alert records its rule, zone, track ID and time ([rules.py](edge/src/cleanscan_edge/rules.py)). Board colours learned on first use are kept in `board_colours.json`, so a kitchen's colour code survives restarts without any configuration.
6. **Output.** Stored images are pixelated on the head region: the top 22% of a standing person's box. A person cut off by the bottom of the picture is close to the camera, so the region spans their whole box and ends just below the shoulders, found by [ViTPose](https://huggingface.co/usyd-community/vitpose-base-simple). When ViTPose is unsure of either shoulder, or finds the head below them, the region grows with the box instead and may cover the hands. The block size grows with the face, so a close-up is as anonymous as a face across the room. Telegram messages go out from a background thread at ≤ 1 per 1.1 s, so a slow network never stalls analysis. Each alert carries inline **Resolved / False alarm** buttons. A long-polling thread receives the answers, edits the message and appends them to `feedback.jsonl`.

On an Apple M4 laptop (MPS), the full stack runs at 11–16 frames/s per camera, two to three times the 5 fps sampling rate.

## Evaluation

Kitchen CCTV labelled for hygiene is not publicly available, so every check runs zero-shot. A trained alternative was measured against it on 787 labelled images and 183 labelled frames:

- [waste-bin dataset](https://huggingface.co/datasets/akirsch1/waste-bin-dataset): 360 simulated and 74 real bins, CC BY-SA 4.0;
- 84 hand-labelled Wikimedia Commons photos of sinks and hands, credited per file in [ml/labels/](ml/labels/);
- 269 head crops from the demo clips;
- 183 frames from two handheld kitchen recordings.

The trained model is a residual linear probe on frozen SigLIP 2 embeddings:

`P(bad) = σ(a · z + wᵀe + b)`, where `z` is the zero-shot log-odds and `e` the 768-d image embedding.

The L2 penalty on `w` is chosen by inner 4-fold CV and the loss is class-balanced, so with little data the probe stays close to calibrated zero-shot. All results are on held-out data:

| Check | Test set | Zero-shot: caught · false alarms | Probe: caught · false alarms |
|-------|----------|---------------------------------:|-----------------------------:|
| Head covering | 269 CCTV crops, leave-one-clip-out | 153/191 · 1/78 | 166/191 · 3/78 |
| Sink | 44 photos, 5-fold CV | 9/11 · 1/33 | 9/11 · 2/33 |
| Sink | 105 frames, handheld recordings | 105/105 | 105/105 |
| Bin | 74 real bins, 5-fold CV (+ simulated) | 5/19 · 6/55 | 11/19 · 14/55 |
| Bin | 78 frames, handheld recordings | 78/78 | 78/78 |

**CleanScan ships the zero-shot model.** Where the probe catches more, it also raises 2–3× the false alarms, and false alarms are what make a manager stop reading alerts. The head probe would also be fit to 9 people from 3 clips. The data that makes training worthwhile is real kitchen footage, and the Telegram feedback buttons collect it: every "False alarm" press saves a labelled hard negative from a real camera. Per-person results and the handheld-camera tests are in [ml/EVAL.md](ml/EVAL.md).

Reproduce: `uv run --project edge python ml/fetch_data.py && uv run --project edge python ml/probe_experiments.py`.

**Cutting boards** were evaluated on 132 hand-labelled Commons photos (59 boards, 73 without one, mostly plates of food). Zero-shot reads the board colour on 54/59, against 29/59 for a dominant-pixel-colour baseline. It places the food on the correct side of raw / ready-to-eat on 50/54; the other 4 are read as an empty board, a miss rather than a false alarm. Raw meat is twice read as raw poultry, so alerts compare food-safety groups by default (`board_exact_food: true` makes them strict). Reproduce: `uv run --project edge python ml/eval_boards.py`.

**Finding sinks and bins** for setup was evaluated on the middle frame of 30 kitchen clips (27 from Pexels and the 3 demo kitchens), with every sink and bin labelled by hand. At its threshold of 0.2, OWLv2 finds all 17 sinks and all 3 bins, along with 12 extra sink boxes and 1 extra bin box that the owner passes over when picking. On photos it finds a sink in 42 of the 44 Commons sinks and a bin in 39 of the 74 real bins. Grounding DINO tiny, the alternative tested, finds 19 of the 44 sinks and 9 of the 74 bins. Reproduce: `uv run --project edge python ml/eval_zone_finder.py --fetch`, then the same script without arguments and with `--summary`.

## Try it

You need macOS or Linux (Windows via WSL) and [uv](https://docs.astral.sh/uv/) (`brew install uv`). uv provisions Python 3.12 and every dependency.

```bash
git clone https://github.com/aliyarovasm/cleanscan.git
cd cleanscan
make demo
```

`make demo` runs `uv sync`, downloads four Pexels clips (`scripts/fetch_samples.sh`) and runs `cleanscan-edge demo`. It writes `outputs/report.html`, plus an event log, alert photos and an annotated video for each clip. The first run downloads about 2 GB of weights from Hugging Face, and the demo then takes about a minute on an M4. It uses CUDA or MPS when available, otherwise the CPU.

```bash
uv run --project edge cleanscan-edge setup                               # alerts and cameras, on a page in the browser
uv run --project edge cleanscan-edge run --config cameras/<name>.yaml    # monitor a camera saved by setup
uv run --project edge cleanscan-edge run --source clip.mp4 --save-video  # check a recorded clip, saving the annotated video
uv run --project edge cleanscan-edge webcam                              # live test with your laptop camera
make test                                                                # unit tests, no models or network needed
```

## Engineering

- **Testable without models.** Detectors, checks, cameras and the Telegram API are injected behind small interfaces. The tests use fakes, and CI (GitHub Actions: ruff and pytest) runs without downloading weights.
- **Camera discovery tested end to end.** A simulated ONVIF camera with a clock three hours off checks the whole exchange: WS-Discovery, clock correction, the WS-Security digest, profile choice, the wrong-password error and the fallback to brand RTSP paths.
- **Swappable models.** A detector implements `predict(image) -> list[Detection]`, and a check implements `update(image, people) -> {track_id: is_bad}`. A fine-tuned PPE detector can replace the zero-shot model without touching the rules.
- **Fails safe.** Telegram network errors are counted, not raised, so they never stop analysis. Stopping a live camera with Ctrl+C still writes the summary and the report.

| Path | Contents |
|------|----------|
| [edge/src/cleanscan_edge/](edge/src/cleanscan_edge/) | Ingest, detector, tracker, zero-shot checks, rules, alerts, Telegram, report, browser camera, camera discovery, setup page |
| [edge/tests/](edge/tests/) | Unit tests for rules, tracking, pipeline, Telegram, camera discovery, the setup page and the browser camera |
| [ml/](ml/) | Data download, evaluations and probe experiments, hand labels with licences, results |
| [configs/](configs/) | Example camera configs for the demo clips and live tests |

## Limitations

- **Test sets are small** and, apart from the head crops, not kitchen CCTV. A pilot has to measure real accuracy.
- **Hand-washing is inferred** from hands staying in the sink zone for 20 s. Soap and rubbing are not checked.
- **Identity is per camera and per stay in view.** A person who leaves comes back with a new ID, so hand-wash history covers one stay, not a whole shift.

## Privacy

CleanScan monitors practices, not identities: it does no face recognition, person IDs are anonymous, video is saved only on request (`--save-video`, for checking recorded clips), faces are pixelated on every saved photo and video, and processing stays on-site. Only the face-pixelated alert photos, the run summary and the report leave the site, through Telegram, and only when the kitchen sets up its own bot. The setup page listens on 127.0.0.1 only, and the bot token and camera passwords stay in git-ignored files readable only by their owner. See [docs/PRIVACY.md](docs/PRIVACY.md).

## Credits and licence

Code: [Apache 2.0](LICENSE). Models: RT-DETRv2, SigLIP 2, OWLv2 and ViTPose (Apache 2.0). Demo clips: Pexels creators listed in [samples/README.md](samples/README.md). Test data: waste-bin dataset by André Kirsch and Jan Rexilius (CC BY-SA 4.0), Wikimedia Commons photos credited per file, and Pexels kitchen clips credited in [ml/labels/kitchen_clips.csv](ml/labels/kitchen_clips.csv). Detections on stock footage are a technical demo, not a statement about the people filmed.

Contact: aliyarovasm@gmail.com
