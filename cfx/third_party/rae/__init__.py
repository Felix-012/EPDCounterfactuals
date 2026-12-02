"""Vendored from RAE (Zheng et al., "Diffusion Transformers with Representation
Autoencoders", ICLR 2026), https://github.com/bytetriper/RAE at commit a4d18c4db766419cbe7cb8c02cd9f7ceb0ec9041, MIT license
(LICENSE here). Unmodified except for relative import names:
decoder.py, decoder_utils.py  <- src/stage1/decoders/{decoder,utils}.py  (ViT-MAE-style decoder)
dinodisc.py, disc_utils.py    <- src/disc/{dinodisc,utils}.py             (frozen DINO-S/8 discriminator)
diffaug.py, gan_loss.py       <- src/disc/{diffaug,gan_loss}.py
"""
