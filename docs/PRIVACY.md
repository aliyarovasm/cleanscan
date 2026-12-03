# Privacy and responsible use

CleanScan analyses video of people at work. These principles apply to every deployment and to the code in this repository.

1. **Staff are informed.** The business must tell employees that cameras are analysed for hygiene (signage plus written notice/consent) before CleanScan is switched on.
2. **Results stay on-site.** The edge worker analyses frames in memory. Each run keeps a photo of each alert, with faces pixelated, and an event log, a summary and a report in its output folder. Video is saved only with `--save-video`, an option for checking recorded clips such as the demo. Output folders are kept until the business deletes them, so the business sets and enforces a retention period (for example, 30 days).
3. **Faces pixelated** on every alert photo, saved video and the live view (on by default, `blur_faces` in the camera config). Alerts are about practices (hand-washing, hairnets, gloves, sinks, bins, cutting boards), not about identifying individuals.
4. **Data stays local where possible.** Inference runs on-site or on a server in the customer's country. Telegram alerts are optional and go through the business's own bot. They carry the face-pixelated alert photos, the run summary and the HTML report (which contains the same photos). No video is sent.
5. **Credentials stay on the machine.** The setup page listens on 127.0.0.1 only and answers only its own page. The bot token is saved in `.env` and camera passwords in `cameras/*.yaml`; both files are readable only by the user who ran setup, and git ignores both. The camera still shown during setup stays in memory and is not saved.
6. **Human in the loop.** Alerts are prompts for a manager to check, not automatic penalties. Every Telegram alert has "Resolved" and "False alarm" buttons; the answers are saved in `feedback.jsonl` and counted in the report.
7. **Legal review before paid launch.** Deployment in Kyrgyzstan must comply with the Law of the Kyrgyz Republic on personal information; a lawyer will review contracts and notices before the first paid customer.
8. **No customer footage in this repository**, ever.
