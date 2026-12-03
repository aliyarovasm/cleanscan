# Demo clips

`make demo` downloads the clips below with `scripts/fetch_samples.sh` and writes a report, alert photos and an annotated video of each clip to `outputs/`.
The clips are not stored in git.

| File | Pexels video | Author | Licence |
|------|--------------|--------|---------|
| `kitchen_chefs_wide.mp4` | [3768941](https://www.pexels.com/video/a-group-of-chefs-busy-working-in-the-restaurant-kitchen-3768941/) | Taryn Elliott | [Pexels License](https://www.pexels.com/license/) |
| `kitchen_cafe_wide.mp4` | [37804847](https://www.pexels.com/video/busy-kitchen-scene-with-chefs-cooking-sandwiches-37804847/) | Doğan Alpaslan Demir | [Pexels License](https://www.pexels.com/license/) |
| `kitchen_team_prep.mp4` | [4123258](https://www.pexels.com/video/people-in-the-kitchen-preparing-food-4123258/) | Rachel Claire | [Pexels License](https://www.pexels.com/license/) |
| `sink_handwash.mp4` | [5593487](https://www.pexels.com/video/woman-washing-her-hands-on-the-sink-5593487/) | RDNE Stock project | [Pexels License](https://www.pexels.com/license/) |

These are stock clips used to illustrate the software. Any detection or alert shown on them is a technical demo, not a statement about the people or businesses filmed.

Rules for adding clips:
- Only self-recorded clips with the consent of everyone shown, or clips whose licence allows this use (add the source and licence above).
- Never add footage from a customer's cameras.

You can also run on your own file or camera:

```bash
uv run --project edge cleanscan-edge run --source path/to/clip.mp4 --config configs/my_camera.yaml --out-dir outputs/clip
uv run --project edge cleanscan-edge run --source "rtsp://user:pass@192.168.1.10:554/Streaming/Channels/102" --out-dir outputs/cam --max-frames 300
```
