PRISM baseline (Kumar et al., MIDL 2025): null-text inversion + prompt-to-prompt editing (from LANCE, Prabhu et al.) in
Stable Diffusion 1.5 with the UNet fine-tuned on CheXpert by the PRISM authors (huggingface.co/amar-kr/PRISM, MIT).
- PRISM code: github.com/Amarkr1/PRISM @ 8c6c642 (MIT); its generate_cf_images.py imports utils.edit_utils / utils.misc_utils, which
  are not in that repository; they are LANCE's (github.com/virajprabhu/LANCE @ 28c39b8, Apache-2.0, LICENSE-LANCE.md), vendored here:
  edit_utils.py, ptp_utils.py, seq_aligner.py (changes marked "(cfx)").
- Base model: stable-diffusion-v1-5/stable-diffusion-v1-5 (the runwayml repository PRISM names was removed from Hugging Face).
- Environment: diffusers 0.24.0, transformers 4.37.2 (PRISM's pins); installed separately from the main environment.
Used by scripts/prism_baseline.py.
