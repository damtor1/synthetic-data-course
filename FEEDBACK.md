# Feedback — Synthetic Data Generation with Diffusion Models

Reviewed commit: `72796f8`

- Meeting 1: you explain oversampling and augmentation but not how you checked them. Add a check, e.g. count the repeated photos or save a grid of augmented images.
- Meeting 2: your model-change pool also changes the prompt, so it isn't a one-setting pool, and that confounds your answer about which setting mattered most.
- Don't build conclusions on differences smaller than the seed spread; several of your claims (augmentation improvement, IP-Adapter trend, inpainting vs. oversampling) are within noise.
- Commit the first augmentation variant and the script that makes your tables and plots, so the results can be reproduced from the repository.
- Add your full name and album number to the README.
