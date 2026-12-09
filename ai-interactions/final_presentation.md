# AI use for the final presentation

**Tool:** Claude (Claude Opus 5.5, Claude desktop app), 9 Dec 2026. **Member:** Reza Ghadiri. Log row `FIN-1`.

- **Slides:** Claude drafted the 13-slide deck and the speaker notes from our repository (findings, figures, CSVs and AI records). Numbers on the slides come from our outputs; we checked them against the CSVs.
- **Script:** the speaker notes were shortened by Claude to fit 10 minutes (`docs/final_script.md`).
- **Video:** Claude first rendered a silent video of the slides with a moving pointer, at the script's estimated pace. **The narration is our own voice** (Tina Moradi), recorded over that video at normal speed.
- **Steering the video:** the first pointer was a red dot that moved mechanically and did not follow the speaker, and a version without a pointer went against the instructor's feedback ("use a pointer"). We asked for a normal mouse cursor that stays still between moves. Claude then transcribed Tina's recording offline (Vosk, word timestamps), aligned the words to the script, and moved the cursor to each card or figure when it is spoken about. Only the cursor was changed; the voice, the slide timing and the speed are unchanged.
- **Checking against the course guide:** we compared the slides with the Moodle outline ("Final Presentation Content") and found the required input-output example missing. Slide 2 now shows one clean test image per class with its defect boxes, the ResNet-18 prediction and the zero-shot CLIP prediction, all taken from `outputs/predictions.csv`. The narration did not change.
