# Evaluation

Results for the current build. The test sets are small, so the numbers validate the method; accuracy in production is measured on labelled footage from pilot kitchens.

Every check except hand-washing uses one image-text model, [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224), zero-shot: a crop is compared with "bad" and "good" text prompts (plus "can't tell" prompts for gloves and auto mode), with no training on kitchen data.

## Summary

| Check | Test data | Accuracy | Violations caught | False alarms |
|-------|-----------|---------:|------------------:|-------------:|
| Head covering | 269 head crops of 9 people, 3 demo CCTV clips | 86% | 153 / 191 | 1 / 78 |
| Gloves | 40 close-up photos of hands, Wikimedia Commons | 82% | 9 / 12 bare | 4 / 28 gloved |
| Sink not cleared | 44 sink photos, Wikimedia Commons | 93% | 9 / 11 | 1 / 33 |
| Sink not cleared | 105 frames of a sink with food left in it, 2 handheld recordings | 100% | 105 / 105 | – |
| Bin full | 74 photos of real bins, [waste-bin dataset](https://huggingface.co/datasets/akirsch1/waste-bin-dataset) | 73% | 5 / 19 | 6 / 55 |
| Bin full | 78 frames of two full bins, 2 handheld recordings | 100% | 78 / 78 | – |
| Cutting-board colour | 59 photos of food on boards, Wikimedia Commons | 92% | 54 / 59 colours | – |
| Cutting-board food, raw vs. ready-to-eat | same 54 boards with food | 93% | 50 / 54 | 0 on the wrong side |

Head covering, gloves and sink are ready for a pilot. The bin check reads overflowing kitchen bins correctly; on the outdoor and industrial bins of the research dataset it catches 5 of 19, so it needs kitchen training data before its alerts are relied on. "–" marks a set with no examples of the good state, where false alarms cannot be counted.

## Zero-shot vs. a trained probe

A trained model was measured against zero-shot on 787 labelled images and 183 labelled video frames. All have open licences or come from the demo clips and two recordings made for this project:

| Data | Images | Labels | Source and licence |
|------|-------:|--------|--------------------|
| Waste bins | 360 simulated, 74 real | full / not full | [akirsch1/waste-bin-dataset](https://huggingface.co/datasets/akirsch1/waste-bin-dataset), CC BY-SA 4.0 |
| Sinks | 44 | 11 with dishes, 33 clear | Wikimedia Commons (CC0, CC BY, CC BY-SA), labelled by hand in [labels/sink.csv](labels/sink.csv) with author and licence per file |
| Hands | 40 | 12 bare, 28 gloved | Wikimedia Commons, labelled by hand in [labels/gloves.csv](labels/gloves.csv) |
| Heads | 269 crops | 191 bare, 78 covered | demo clips, [head_cover_labels.yaml](head_cover_labels.yaml) |
| Handheld recordings | 183 frames | sink with food left in it, full bins | 2 home-kitchen recordings, labelled by frame (not published: they show the person filming) |

The trained model is a residual linear probe on frozen SigLIP 2 embeddings: `P(bad) = sigmoid(a · zero_shot_logit + w · embedding + b)`. The L2 penalty on `w` is chosen by inner cross-validation, so with little data the probe stays close to calibrated zero-shot. Every number is measured on images the probe was not trained on:

| Check | Test | Zero-shot: caught / false alarms | Trained probe: caught / false alarms |
|-------|------|------:|------:|
| Bin | real bins, probe trained on simulated bins only | 5/19 · 6/55 | 10/19 · 19/55 |
| Bin | real bins, 5-fold CV (simulated + 4/5 of real) | 5/19 · 6/55 | 11/19 · 14/55 |
| Bin | handheld recordings | 78/78 | 78/78 |
| Sink | Commons sinks, 5-fold CV | 9/11 · 1/33 | 9/11 · 2/33 |
| Sink | handheld recordings, probe trained on Commons only | 105/105 | 105/105 |
| Head | demo crops, leave-one-clip-out | 153/191 · 1/78 | 166/191 · 3/78 |

**CleanScan ships the zero-shot model, and the new data serve as test sets.**

- On bins, training doubles the catch rate on real bins but raises false alarms 2–3×. Simulated bins transfer poorly to photos.
- On sinks and the kitchen recordings, training changes nothing.
- On heads, the gain (+13 caught) comes with 3× the false alarms, and a probe trained on 9 people from the demo clips would fit those people.

For a manager, false alarms are the fastest way to lose trust. Labelled footage from real kitchen cameras is what would make training pay, and the Telegram "False alarm" button collects it (see below). Gloves have no trained probe: 40 images are too few to train and test on.

Reproduce: `uv run --project edge python ml/fetch_data.py`, then `uv run --project edge python ml/probe_experiments.py` (writes [results.json](results.json)).

## Cutting boards (cross-contamination)

**Task:** kitchens keep one board colour per food group. CleanScan learns what each colour is for on its first use and alerts when that board is later used for food on the other side of raw (meat, poultry, fish) / ready-to-eat. That needs two readings per check: the board's colour and the food on it.

**Data:** 132 Wikimedia Commons photos labelled by hand in [labels/boards.csv](labels/boards.csv): 54 boards with food (29 vegetables, 11 bread, 8 raw meat, 3 cheese, 2 cooked, 1 raw fish), 5 empty boards, and 73 photos without a board (mostly plates of food) for the auto-mode gate. Most boards are wood (37) or white (13); 9 are coloured plastic.

`uv run --project edge python ml/eval_boards.py`

| Reading | Result |
|---------|-------:|
| Board colour, joint colour and food prompts (used) | **54 / 59** (coloured boards 7 / 9) |
| Board colour, colour prompts alone | 46 / 59 |
| Board colour, dominant pixel colour (baseline) | 29 / 59 (coloured boards 2 / 9) |
| Food, exact category | 47 / 54 |
| Food, raw vs. ready-to-eat | **50 / 54**, 0 on the wrong side; 4 read as "empty board" |
| Empty boards recognised as empty | 5 / 5 |
| Auto mode: boards recognised / non-boards rejected | 58 / 59 · 65 / 73 |

**Findings:**
- Asked alone, the model lets the food's colour leak into the board's: green vegetables make white and wooden boards "green", red meat makes them "red", and a yellow lemon makes a blue board "yellow". Asking for colour and food together ("chopped vegetables on a white plastic cutting board") explains the food's colour away, from 46 to 54 of 59. The prompt design was chosen on this set, so 54/59 may be optimistic.
- The pixel baseline fails because the largest colour cluster is often the food or the table.
- Raw meat is read as raw poultry twice (pale liver dusted with flour). Alerts therefore compare food-safety groups by default, so a mix-up inside "raw" raises no false alarm.
- End to end, a video of raw meat on a white board, then vegetables on a white board, gives "White board is now for raw meat (first use)" at 3 s and a cross-contamination alert at 13 s.
- "Cutting board" prompts in the sink and bin checks' "something else" group keep 4 of the 59 board photos from being read as a sink or bin. On the 507 frames of the handheld recordings they change 2 frames (clear sink / empty bin → something else) and no alerts.

## Head covering, per person

`uv run --project edge python ml/eval_head_cover.py google/siglip-base-patch16-224 google/siglip2-base-patch16-224`

| Model | Accuracy | Bare heads caught | False alarms | People correct (majority vote) |
|-------|---------:|------------------:|-------------:|-------------------------------:|
| SigLIP base | 71% | 59% | 0% | 7 / 9 |
| **SigLIP 2 base** (default) | **86%** | **80%** | **1%** | **8 / 9** |

| Person | Truth | Crops flagged bare |
|--------|-------|-------------------:|
| Café #1, man in patterned cap (behind a colleague) | covered | 0 / 4 |
| Café #2, woman with hair bun | bare | 34 / 48 |
| Café #3, bald man seen from behind | bare | 39 / 45 |
| Café #4, man in patterned cap | covered | 1 / 37 |
| Restaurant #1, chef in backwards cap | covered | 0 / 37 |
| Restaurant #2, chef bent over in dim light | bare | 15 / 33 ✗ |
| Bakery #1, #2, #4 | bare | 31 / 31, 30 / 30, 4 / 4 |

The one person missed by the clip-level vote is a chef bent over the counter in dim light, with the head mostly hidden. The live pipeline still flags him, because it votes over recent checks rather than over the whole clip.

## Person tracking

Distinct person IDs on the four demo clips against real people (counted by hand): 19 with plain IoU matching, **12** with the CleanScan tracker, for 11 real people. The tracker removes duplicate boxes, continues tracks through low-confidence frames, rejoins lost tracks and confirms new ones only after 3 frames. The extra ID is a café worker hidden behind the grill for about a second.

## Handheld kitchen recordings

Two recordings (107 s and 96 s) from a laptop camera carried around a home kitchen, with no zones set. In auto mode the whole picture is compared with sink, bin and "something else" prompts.

- Every frame of a sink with food left in it and of two full bins is read correctly (table above).
- In the first recording, of 153 frames showing a face, walls, ceiling or counter, 86% are read as "something else" and the rest as a clean sink or empty bin, which never raises an alert.
- The first recording replayed through the live server, and the second recorded live through it, each raise one "sink not cleared" and one "bin full" alert.
- Face close-ups: when a person is cut off by the bottom of the frame, the hands crop starts below the estimated head, and "face close-up" prompts count as "can't tell". With both, 2 of 246 close-up crops are flagged as bare hands (51 with the plain hands band), no glove alert fires, and the demo-clip results are unchanged.

## Finding sinks and bins for setup

**Task:** in a still from a new camera, propose the sinks and bins as numbered boxes. The owner picks the hand-wash sink and the bins to watch from these boxes and taps anything missed.

**Data:** the middle frame of 30 kitchen clips: 27 Pexels clips filmed wide enough to show a whole person ([labels/kitchen_clips.csv](labels/kitchen_clips.csv), with authors) and the 3 demo kitchens. Every sink and bin in them is labelled by hand in [labels/zone_scenes.csv](labels/zone_scenes.csv): 17 sinks and 3 bins. For photos, the 44 Commons sinks and the 74 real bins above, scored on whether a sink (bin) is found.

`uv run --project edge python ml/eval_zone_finder.py --fetch`, then the script without arguments, then with `--summary`

| OWLv2 threshold | Sinks found (of 17) | Extra sink boxes | Bins found (of 3) | Extra bin boxes | Sink photos (of 44) | Bin photos (of 74) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 17 | 47 | 3 | 23 | 43 | 49 |
| **0.2** (used) | **17** | **12** | **3** | **1** | **42** | **39** |
| 0.3 | 16 | 1 | 2 | 0 | 41 | 30 |

The threshold of 0.2 is the highest that still finds the sink in 95% of the sink photos; it was set on the photos, not on the kitchen frames. [Grounding DINO tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) at its default threshold finds a sink in 19 of the 44 photos and a bin in 9 of the 74, so setup uses OWLv2.

## Face pixelation on close-ups

**Task:** hide the face of a person close to the camera without hiding what they are doing. A person whose box reaches the bottom of the picture is close, and their head fills more of the box, so the blur spans the box and grows with its width. When their arms reach out to a sink, that region covers the hands as well: in the hand-wash clip it hid the whole wash.

**Method:** [ViTPose](https://huggingface.co/usyd-community/vitpose-base-simple) (base) finds the shoulders and head points in each close-up box. If both shoulders score at least 0.5 and no head point scoring 0.3 or more lies below them, the blur keeps the box's full width and ends a quarter of a shoulder width below the lower shoulder, never above 22% of the box height. Otherwise the box alone decides, as before. The pose can only shorten the region, never move it.

**Data:** every frame, at 5 fps, of the four demo clips and the two handheld recordings, whose close-ups are mostly the face of the person filming.

`uv run --project edge python ml/eval_close_up_blur.py samples/*.mp4 --review <folder>`

| Clips | Close-up boxes | Blur ended below the shoulders |
|---|---:|---:|
| Hand-wash sink | 42 | 42 |
| Café, restaurant and bakery | 168 | 130 |
| Handheld recordings | 303 | 3 |

- In the sink clip the wash is now visible from start to end, and the band at the top covers the woman's face, which is mostly above the picture.
- In the handheld recordings the face often fills the picture, ViTPose is rarely sure of both shoulders, and the blur stays as large as before. In the 3 boxes where it ended below the shoulders, the face is still pixelated. Those frames, and frames from every demo clip, were checked by eye.
- The glove check still starts its hands crop below the head as estimated from the box alone, so its results above are unchanged.

## Feedback loop

Every Telegram alert has **✅ Resolved** and **❌ False alarm** buttons. Answers are saved next to the snapshot in `feedback.jsonl`, and the report counts false alarms. These labelled snapshots from real cameras are the training data the probe comparison above calls for.
