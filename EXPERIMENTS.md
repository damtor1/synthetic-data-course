# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?
- **How `oversample()` works:** Given the 15 Egyptian Mau training photos and a fixed budget of 55 added examples, `oversample()` computes `full_repeats, remainder = divmod(budget, len(minority_photos))` (which yields 3 full repeats = 45 copies, and a remainder of 10). It repeats every photo 3 times, deterministically selects 10 distinct photos without replacement via `rng.sample(list(minority_photos), remainder)` so that every photo is repeated either 3 or 4 times (differing by at most 1 copy), and shuffles the final 55-element list in-place using `rng.shuffle(chosen)` for seed-level reproducibility.
- **How `augment()` works, and why these transforms:** Because `TRAIN_TRANSFORM` in `train.py` already applies `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomHorizontalFlip()`, and `ColorJitter(0.15, 0.15, 0.15)` to every training image, `augment()` defines a module-level `torchvision.transforms.Compose` pipeline that operates on PIL images before `TRAIN_TRANSFORM` without introducing redundant cropping. We evaluated two variants in an ablation study:
  - **`m1-augment` (stronger affine + colour jitter):** Combines `RandomHorizontalFlip(p=0.5)`, `RandomAffine(degrees=15, translate=(0.08, 0.08), scale=(0.9, 1.1), interpolation=BILINEAR)`, and `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)`.
  - **`m1-augment-v2` (milder rotation + colour jitter, chosen after ablation):** Combines `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=8, interpolation=BILINEAR)`, and `ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)` (no hue shift and no extra affine translation/scaling). Because `TRAIN_TRANSFORM` subsequently applies its own random crop and colour jitter, keeping the minority-specific augmentation milder avoids compounding geometric and colour distortions that can obscure the fine spotted coat pattern of Egyptian Mau. On validation, `m1-augment-v2` improved mean Egyptian Mau recall from `0.650 ± 0.061` to `0.670 ± 0.076` and mean Macro-F1 from `0.877 ± 0.013` to `0.889 ± 0.018`.
- **Commands:**
  ```bash
  uv run synth-data
  uv run pytest
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment
  uv run synth-train --name m1-augment-v2 --method augment
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  uv run synth-test --run m1-augment-v2
  ```
- **Results on validation:**

  | Run | Method | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.450 | 0.500 | 0.550 | 0.400 | 0.600 | **0.500 ± 0.079** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.861 | 0.851 | 0.877 | 0.846 | 0.865 | **0.860 ± 0.012** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.750 | 0.650 | 0.650 | 0.700 | 0.700 | **0.690 ± 0.042** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.905 | 0.868 | 0.898 | 0.886 | 0.892 | **0.890 ± 0.014** |
  | `m1-augment` | `augment` (v1: stronger) | Egyptian Mau Recall | 0.600 | 0.600 | 0.650 | 0.750 | 0.650 | **0.650 ± 0.061** |
  | `m1-augment` | `augment` (v1: stronger) | Macro-F1 | 0.871 | 0.858 | 0.879 | 0.893 | 0.885 | **0.877 ± 0.013** |
  | `m1-augment-v2` | `augment` (v2: milder) | Egyptian Mau Recall | 0.600 | 0.600 | 0.650 | 0.750 | 0.750 | **0.670 ± 0.076** |
  | `m1-augment-v2` | `augment` (v2: milder) | Macro-F1 | 0.877 | 0.871 | 0.879 | 0.905 | 0.912 | **0.889 ± 0.018** |

  ![Meeting 1 Validation Comparison](evidence/m1_comparison.png)

- **What I see:** On the imbalanced dataset (`m1-real`), the classifier recognises only half of the validation Egyptian Mau photos on average (`0.500 ± 0.079` recall), while achieving `0.860 ± 0.012` Macro-F1 across all eight breeds. Restoring class balance with 55 evenly distributed copies in `m1-oversample` yields the strongest and most consistent validation improvement: Egyptian Mau recall jumps by +19.0 percentage points to `0.690 ± 0.042` (with every seed reaching at least 0.650), and Macro-F1 rises to `0.890 ± 0.014`, confirming that balancing the minority class does not harm the other seven breeds. Notably, even `m1-oversample` benefits from mild stochastic diversity because `TRAIN_TRANSFORM` applies random resized cropping, horizontal flipping, and colour jitter each time an oversampled copy is drawn. Adding an explicit pre-transform in `m1-augment` (stronger affine + hue/colour jitter) also substantially outperforms `m1-real` (`0.650 ± 0.061` recall, `0.877 ± 0.013` Macro-F1), but slightly trails `m1-oversample` because stacking two layers of colour and geometric distortion slightly blurs the breed's distinctive markings. Reducing the transform intensity in our ablation run `m1-augment-v2` closes most of that gap on validation (`0.670 ± 0.076` recall, `0.889 ± 0.018` Macro-F1, reaching `0.750` recall and `0.912` Macro-F1 on seed 4).
- **Test results of the three baselines:**

  | Run | Method | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.467 | 0.500 | 0.567 | 0.433 | 0.600 | **0.513 ± 0.069** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.843 | 0.849 | 0.880 | 0.839 | 0.864 | **0.855 ± 0.017** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.700 | 0.667 | 0.667 | 0.700 | 0.733 | **0.693 ± 0.028** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.883 | 0.882 | 0.886 | 0.875 | 0.866 | **0.878 ± 0.008** |
  | `m1-augment` | `augment` (v1: stronger) | Egyptian Mau Recall | 0.633 | 0.600 | 0.667 | 0.700 | 0.700 | **0.660 ± 0.043** |
  | `m1-augment` | `augment` (v1: stronger) | Macro-F1 | 0.869 | 0.859 | 0.890 | 0.895 | 0.882 | **0.879 ± 0.015** |
  | `m1-augment-v2` | `augment` (v2: milder, chosen) | Egyptian Mau Recall | 0.633 | 0.633 | 0.667 | 0.700 | 0.667 | **0.660 ± 0.028** |
  | `m1-augment-v2` | `augment` (v2: milder, chosen) | Macro-F1 | 0.860 | 0.869 | 0.882 | 0.883 | 0.882 | **0.875 ± 0.010** |

## Meeting 2 — Text-to-image generation

- **Question:** Can unconditioned text-to-image (T2I) diffusion pools improve Egyptian Mau recognition beyond classical oversampling and augmentation, and how do guidance scale, denoising step count, and model architecture (SD 1.5 vs. SDXL-Turbo) affect visual fidelity and downstream classifier accuracy?
- **Setting changed in each pool (one at a time):**

  | Pool | Model | Steps | Guidance | Scheduler | Prompts | Usable / Total (`manifest.jsonl`) | Changed Setting |
  | --- | --- | ---: | ---: | --- | --- | ---: | --- |
  | `m2-base` | `sd15` | 30 | 7.5 | `dpm` | 2 alternating prompts (indoor lighting / studio portrait on a rug) | 109 / 110 (1 `safety_blocked`) | Baseline T2I configuration |
  | `m2-guidance15` | `sd15` | 30 | **15.0** | `dpm` | Same 2 alternating prompts | 110 / 110 | Increased classifier-free guidance (`7.5 -> 15.0`) |
  | `m2-steps10` | `sd15` | **10** | 7.5 | `dpm` | Same 2 alternating prompts | 109 / 110 (1 `safety_blocked`) | Reduced denoising steps (`30 -> 10`) |
  | `m2-sdxl-turbo` | **`sdxl-turbo`** | **4** | **0.0** | `default` | 1 close-up prompt ("a sharp close-up photo of an Egyptian Mau cat...") | 110 / 110 | Architecture switched to adversarial-distilled `sdxl-turbo` |

- **Commands:**
  ```bash
  # Generation commands (executed on GPU to create pools/)
  uv run synth-generate --name m2-base \
      --prompt "a clear photography of a spotted Egyptian Mau cat, green gooseberry eyes, detailed fur, indoor lighting" \
      --prompt "a studio portrait of an Egyptian Mau cat sitting on a rug, sharp focus, natural colors" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"
  uv run synth-generate --name m2-guidance15 --guidance 15.0 \
      --prompt "a clear photography of a spotted Egyptian Mau cat, green gooseberry eyes, detailed fur, indoor lighting" \
      --prompt "a studio portrait of an Egyptian Mau cat sitting on a rug, sharp focus, natural colors" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"
  uv run synth-generate --name m2-steps10 --steps 10 \
      --prompt "a clear photography of a spotted Egyptian Mau cat, green gooseberry eyes, detailed fur, indoor lighting" \
      --prompt "a studio portrait of an Egyptian Mau cat sitting on a rug, sharp focus, natural colors" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"
  uv run synth-generate --name m2-sdxl-turbo --model sdxl-turbo \
      --prompt "a sharp close-up photo of an Egyptian Mau cat with dark spots on light silver fur, green eyes" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"

  # Classifier training & evaluation commands
  uv run synth-train --name m2-base --method synthetic --pool m2-base
  uv run synth-train --name m2-guidance15 --method synthetic --pool m2-guidance15 --tag guidance=15
  uv run synth-train --name m2-steps10 --method synthetic --pool m2-steps10 --tag steps=10
  uv run synth-train --name m2-sdxl-turbo --method synthetic --pool m2-sdxl-turbo --tag model=sdxl-turbo
  uv run synth-test --run m2-base
  ```
- **Contact sheets:**
  - [`pools/m2-base/contact-sheet.jpg`](pools/m2-base/contact-sheet.jpg): Good pose and scene variety (alternating between close-up portraits and full-body shots sitting or lying on patterned rugs, e.g., `#3`, `#4`, `#9`, `#14`). However, several typical SD 1.5 failure modes appear: **coat pattern confusion** (`#1` shows large hollow rosettes typical of a Bengal rather than discrete Egyptian Mau spots; `#7` and `#23` show heavy mackerel stripes on the legs and chest), **anatomical truncation/cropping** (`#5` renders a headless cat body on a rug), and **ocular/close-up artifacts** (`#0` and `#12` are extreme macro shots of the nose bridge with cloudy, cataract-like or glowing eyes).
  - [`pools/m2-guidance15/contact-sheet.jpg`](pools/m2-guidance15/contact-sheet.jpg): Doubling guidance to `15.0` forces stronger adherence to prompt tokens, which fixes the headless framing in `#5` and restores full faces in `#0` and `#12`. However, it introduces **colour oversaturation and high-contrast posterisation**: eyes turn neon green or glowing amber (`#0`, `#4`, `#6`, `#10`, `#20`), fur contrast becomes harsh and synthetic-looking, and **anatomical elongation** appears (`#21` has an unnaturally long, rigid tail extending across the floor).
  - [`pools/m2-steps10/contact-sheet.jpg`](pools/m2-steps10/contact-sheet.jpg): With only 10 DPM solver steps, overall composition matches `m2-base` for easy seeds (`#4`, `#8`, `#14`), but under-converged trajectories produce severe **structural and anatomical deformations**: **multi-body / conjoined cats** (`#3` and `#21` fuse two cat bodies and extra limbs on the rug), **melted facial geometry** (`#7` has a collapsed head merged into the torso; `#6` and `#12` have distorted ear cartilage and Asymmetric eyes), and rougher high-frequency fur textures.
  - [`pools/m2-sdxl-turbo/contact-sheet.jpg`](pools/m2-sdxl-turbo/contact-sheet.jpg): Every single image in the 24-sample sheet is sharp, well-lit, and anatomically coherent, with realistic silver-spotted fur and green eyes. Yet it suffers from severe **compositional mode collapse**: because `sdxl-turbo` runs with `guidance=0.0` in 4 steps from a single close-up prompt, all 24 images are nearly identical tight frontal face crops filling 90% of the frame, providing zero full-body posture, background, or scale diversity.
- **Results on validation:**

  | Run | Method / Pool | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.450 | 0.500 | 0.550 | 0.400 | 0.600 | **0.500 ± 0.079** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.861 | 0.851 | 0.877 | 0.846 | 0.865 | **0.860 ± 0.012** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.750 | 0.650 | 0.650 | 0.700 | 0.700 | **0.690 ± 0.042** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.905 | 0.868 | 0.898 | 0.886 | 0.892 | **0.890 ± 0.014** |
  | `m1-augment-v2` | `augment` (v2: milder) | Egyptian Mau Recall | 0.600 | 0.600 | 0.650 | 0.750 | 0.750 | **0.670 ± 0.076** |
  | `m1-augment-v2` | `augment` (v2: milder) | Macro-F1 | 0.877 | 0.871 | 0.879 | 0.905 | 0.912 | **0.889 ± 0.018** |
  | `m2-base` | `synthetic` (`sd15`, g=7.5, s=30) | Egyptian Mau Recall | 0.850 | 0.800 | 0.800 | 0.900 | 0.850 | **0.840 ± 0.042** |
  | `m2-base` | `synthetic` (`sd15`, g=7.5, s=30) | Macro-F1 | 0.931 | 0.881 | 0.893 | 0.925 | 0.919 | **0.910 ± 0.022** |
  | `m2-guidance15` | `synthetic` (`sd15`, g=15.0, s=30) | Egyptian Mau Recall | 0.850 | 0.800 | 0.700 | 0.800 | 0.850 | **0.800 ± 0.061** |
  | `m2-guidance15` | `synthetic` (`sd15`, g=15.0, s=30) | Macro-F1 | 0.925 | 0.888 | 0.893 | 0.906 | 0.913 | **0.905 ± 0.015** |
  | `m2-steps10` | `synthetic` (`sd15`, g=7.5, s=10) | Egyptian Mau Recall | 0.850 | 0.800 | 0.800 | 0.900 | 0.850 | **0.840 ± 0.042** |
  | `m2-steps10` | `synthetic` (`sd15`, g=7.5, s=10) | Macro-F1 | 0.931 | 0.887 | 0.899 | 0.913 | 0.919 | **0.910 ± 0.017** |
  | `m2-sdxl-turbo` | `synthetic` (`sdxl-turbo`, g=0.0, s=4) | Egyptian Mau Recall | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | **0.670 ± 0.057** |
  | `m2-sdxl-turbo` | `synthetic` (`sdxl-turbo`, g=0.0, s=4) | Macro-F1 | 0.897 | 0.854 | 0.874 | 0.899 | 0.880 | **0.881 ± 0.019** |

  ![Meeting 2 Validation Comparison](evidence/m2_comparison.png)

- **What I see:** Adding 55 diverse SD 1.5 text-to-image examples (`m2-base` and `m2-steps10`) substantially outperforms every real-data baseline from Meeting 1 on the validation split. Specifically, `m2-base` boosts mean Egyptian Mau recall to `0.840 ± 0.042` (+34.0 pp over `m1-real` and +15.0 pp over `m1-oversample`) while simultaneously raising overall 8-breed Macro-F1 to `0.910 ± 0.022` (vs. `0.890 ± 0.014` for `m1-oversample`). Even though occasional SD 1.5 samples have anatomical flaws, the new combinations of poses, lighting, and spotted fur patterns prevent the classifier from overfitting to the 15 training photos. Comparing the four pools reveals an important lesson: **structural and compositional diversity matters much more to the classifier than per-image photorealism**:
  1. `m2-sdxl-turbo` looks the cleanest to the human eye, yet performs worst among all synthetic pools (`0.670 ± 0.057` recall, `0.881 ± 0.019` Macro-F1 — slightly below `m1-oversample`), because 55 nearly identical frontal face close-ups do not teach the classifier to recognise full-body Egyptian Mau cats in varied validation scenes.
  2. Increasing guidance to `15.0` (`m2-guidance15`) reduces validation recall from `0.840` to `0.800 ± 0.061` (and Macro-F1 to `0.905 ± 0.015`), as oversaturated neon eye colours and harsh contrast shift the synthetic images away from the natural colour distribution of real Oxford-IIIT Pet photos.
  3. Reducing DPM steps from 30 to 10 (`m2-steps10`) matches `m2-base` in mean recall (`0.840 ± 0.042`) and Macro-F1 (`0.910 ± 0.017`), showing that CNN feature extractors are surprisingly tolerant of occasional anatomical artifacts as long as discriminative coat textures and pose variety are preserved.
- **Pool I take forward, and why:** I take **`m2-base`** forward. On validation, `m2-base` ties with `m2-steps10` for the highest Egyptian Mau recall (`0.840 ± 0.042`, with every seed between `0.800` and `0.900`) and highest mean Macro-F1 (`0.910`), while exhibiting far fewer anatomical deformities (such as conjoined bodies or melted heads) on its contact sheet than `m2-steps10`. Moreover, `m2-base` provides the standard 30-step, `guidance=7.5` reference configuration and prompt pair that we can hold fixed when sweeping `img2img` strength and `IP-Adapter` scale in Meeting 3.
- **Its test result, compared with the baselines:**

  | Run | Method | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.467 | 0.500 | 0.567 | 0.433 | 0.600 | **0.513 ± 0.069** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.843 | 0.849 | 0.880 | 0.839 | 0.864 | **0.855 ± 0.017** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.700 | 0.667 | 0.667 | 0.700 | 0.733 | **0.693 ± 0.028** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.883 | 0.882 | 0.886 | 0.875 | 0.866 | **0.878 ± 0.008** |
  | `m1-augment-v2` | `augment` (v2: milder) | Egyptian Mau Recall | 0.633 | 0.633 | 0.667 | 0.700 | 0.667 | **0.660 ± 0.028** |
  | `m1-augment-v2` | `augment` (v2: milder) | Macro-F1 | 0.860 | 0.869 | 0.882 | 0.883 | 0.882 | **0.875 ± 0.010** |
  | `m2-base` | `synthetic` (`m2-base`, chosen) | Egyptian Mau Recall | 0.800 | 0.733 | 0.733 | 0.733 | 0.733 | **0.747 ± 0.030** |
  | `m2-base` | `synthetic` (`m2-base`, chosen) | Macro-F1 | 0.900 | 0.908 | 0.900 | 0.908 | 0.886 | **0.900 ± 0.009** |

  On the held-out test set (240 photos), `m2-base` clearly outperforms all three real-data baselines, improving mean Egyptian Mau recall to **`0.747 ± 0.030`** (+23.4 pp over `m1-real`, +5.4 pp over `m1-oversample`, and +8.7 pp over `m1-augment-v2`) and raising test Macro-F1 to **`0.900 ± 0.009`** (+2.2 pp over `m1-oversample`).

## Meeting 3 — Generation from training photos

- **Question:** How close to the real photos should the synthetic images be?
- **Experimental design — `img2img` strength sweep and `IP-Adapter` scale sweep:** Holding the exact `m2-base` text-to-image configuration fixed (`sd15`, `dpm` scheduler, `steps=30`, `guidance=7.5`, `seed=1000`, `size=512`, and the same two alternating prompts and negative prompt), we conditioned generation on all 15 Egyptian Mau training photos (`Egyptian_Mau_104` through `Egyptian_Mau_192`, cycled deterministically across the 110-image pool) using two complementary mechanisms:
  - **`img2img` (`--mode img2img`, `strength` ∈ `{0.3, 0.5, 0.7, 0.9}`):** Starts from a noised latent of the training photo and denoises for `effective_steps = int(steps * strength)` steps (`9, 15, 21, 27` out of `30`). Lower `strength` stays close to the source photo's pixel layout, pose, and background; higher `strength` replaces more of the latent with Gaussian noise, moving *further* from the training photo.
  - **`IP-Adapter` (`--mode ip-adapter`, `ip_adapter_scale` ∈ `{0.3, 0.5, 0.7, 1.0}`):** Denoises from pure Gaussian noise for the full `effective_steps = 30` steps at every scale while injecting CLIP image embeddings of the training photo (`h94/IP-Adapter`, `ip-adapter_sd15.safetensors`) via decoupled cross-attention. Increasing `scale` pulls the generated image *closer* to the source photo's visual attributes and style.

  | Pool | Mode | Swept Parameter | `steps` | `effective_steps` (`manifest.jsonl`) | Usable / Total (`manifest.jsonl`) | Distance from Training Photos |
  | --- | --- | ---: | ---: | ---: | ---: | --- |
  | `m3-img2img-str0.3` | `img2img` | `strength = 0.3` | 30 | 9 | 110 / 110 | Very close (near-copies) |
  | `m3-img2img-str0.5` | `img2img` | `strength = 0.5` | 30 | 15 | 110 / 110 | Moderately close |
  | `m3-img2img-str0.7` | `img2img` | `strength = 0.7` | 30 | 21 | 110 / 110 | Moderately far |
  | `m3-img2img-str0.9` | `img2img` | `strength = 0.9` | 30 | 27 | 109 / 110 (1 `safety_blocked`) | Far (near-T2I novelty) |
  | `m3-ip-scale0.3` | `ip-adapter` | `scale = 0.3` | 30 | 30 | 110 / 110 | Mild image conditioning (farther) |
  | `m3-ip-scale0.5` | `ip-adapter` | `scale = 0.5` | 30 | 30 | 110 / 110 | Moderate image conditioning |
  | `m3-ip-scale0.7` | `ip-adapter` | `scale = 0.7` | 30 | 30 | 108 / 110 (2 `safety_blocked`) | Strong image conditioning |
  | `m3-ip-scale1.0` | `ip-adapter` | `scale = 1.0` | 30 | 30 | 104 / 110 (6 `safety_blocked`) | Maximum image conditioning (closest) |

- **Commands:**
  ```bash
  # Generation commands (executed on GPU with fixed m2-base prompts and negative prompt)
  for s in 0.3 0.5 0.7 0.9; do
    uv run synth-generate --name m3-img2img-str$s --mode img2img --strength $s \
      --prompt "a clear photography of a spotted Egyptian Mau cat, green gooseberry eyes, detailed fur, indoor lighting" \
      --prompt "a studio portrait of an Egyptian Mau cat sitting on a rug, sharp focus, natural colors" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"
  done

  for c in 0.3 0.5 0.7 1.0; do
    uv run synth-generate --name m3-ip-scale$c --mode ip-adapter --ip-adapter-scale $c \
      --prompt "a clear photography of a spotted Egyptian Mau cat, green gooseberry eyes, detailed fur, indoor lighting" \
      --prompt "a studio portrait of an Egyptian Mau cat sitting on a rug, sharp focus, natural colors" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs"
  done

  # Classifier training (5 seeds each)
  for s in 0.3 0.5 0.7 0.9; do
    uv run synth-train --name m3-img2img-str$s --method synthetic --pool m3-img2img-str$s --tag mode=img2img --tag strength=$s
  done
  for c in 0.3 0.5 0.7 1.0; do
    uv run synth-train --name m3-ip-scale$c --method synthetic --pool m3-ip-scale$c --tag mode=ip-adapter --tag scale=$c
  done

  # Dual final test evaluation (best img2img + best ip-adapter selected on validation)
  uv run synth-test --run m3-img2img-str0.9
  uv run synth-test --run m3-ip-scale0.3
  ```

- **Contact sheets (paired side-by-side with the 15 real Egyptian Mau training photos):**
  - **img2img sweep:**
    - [`pools/m3-img2img-str0.3/contact-sheet.jpg`](pools/m3-img2img-str0.3/contact-sheet.jpg) (`effective_steps = 9`): Almost pixel-identical copies of the 15 training photos. Every pose, camera angle, and background is frozen verbatim — including unwanted source artifacts: the gold cursive `"© Chanan"` photographer watermark in `#5` and `#20` (`Egyptian_Mau_124`), the `"Helmi"` watermark in the bottom-left corner of `#2` and `#17` (`Egyptian_Mau_119`), and the wire-mesh cage bars and brick wall in `#6` and `#21` (`Egyptian_Mau_134`). Only micro-textures on the fur and eyes are lightly re-sharpened.
    - [`pools/m3-img2img-str0.5/contact-sheet.jpg`](pools/m3-img2img-str0.5/contact-sheet.jpg) (`effective_steps = 15`): Still locks in the source silhouette, pose, and scene geometry (e.g., `#1`/`#16` perched on the beige chair by venetian blinds, `#3`/`#18` on the pink blanket, `#7`/`#22` upside-down on the mint backdrop), while sharpening and darkening the coat spots (`#0`, `#2`, `#6`, `#14`). Photographer watermarks begin to dissolve (`#2`/`#17` erase `"Helmi"` and `#5` removes `"© Chanan"`, though `#20` turns it into garbled white text), whereas the wire-mesh cage in `#6` and `#21` remains clearly intact.
    - [`pools/m3-img2img-str0.7/contact-sheet.jpg`](pools/m3-img2img-str0.7/contact-sheet.jpg) (`effective_steps = 21`): Clear transition from editing to re-synthesis. Both watermarks (`#2`/`#17`, `#5`/`#20`) and the wire-mesh cage (`#6` replaced by vertical wood paneling; `#21` replaced by a patterned tapestry rug) disappear completely. Poses diverge substantially from the sources: `#1` moves from the chair onto a patterned rug, `#16` turns into a close-up portrait, `#7` and `#22` abandon the upside-down posture for lying or top-down views, and `#3`/`#18` sit upright instead of reclining.
    - [`pools/m3-img2img-str0.9/contact-sheet.jpg`](pools/m3-img2img-str0.9/contact-sheet.jpg) (`effective_steps = 27`): Replacing 90% of the initial latent with noise yields genuinely new poses, framings, and indoor scenes while keeping only coarse colour/luminance cues from the source photo. For example, `#0` (`Egyptian_Mau_104`) becomes a green-eyed close-up portrait, `#4` (`Egyptian_Mau_123`) reclines on a dark velvet sofa beside a lamp, `#6` and `#21` (`Egyptian_Mau_134`) completely replace the cage with warm indoor portraits and a fluffy beige rug, `#8` (`Egyptian_Mau_147`) becomes a frontal kitten face crop, and `#22` (`Egyptian_Mau_144`) lies calmly on a white surface. All watermarks and cage artifacts are absent.
  - **IP-Adapter sweep:**
    - [`pools/m3-ip-scale0.3/contact-sheet.jpg`](pools/m3-ip-scale0.3/contact-sheet.jpg) (`effective_steps = 30`): Generates completely new poses and indoor backgrounds while faithfully transferring the source photo's coat colour palette and spot pattern (e.g., bronze/warm coats in `#1`, `#12`, `#16` stay warm-toned; silver-spotted coats in `#4`, `#11`, `#19` stay cool silver). Photographer watermarks (`#2`/`#17`, `#5`/`#20`) never appear, and the wire-mesh cage in `#6`/`#21` is not copied verbatim, though subtle semantic colour/scene bleeding occurs (purple floor in `#12`, red fabric in `#13`).
    - [`pools/m3-ip-scale0.5/contact-sheet.jpg`](pools/m3-ip-scale0.5/contact-sheet.jpg) (`effective_steps = 30`): Stronger coat-pattern fidelity, but pose diversity narrows toward repetitive upright three-quarter seated studio portraits (`#4`, `#5`, `#7`, `#8`, `#9`, `#11`, `#16`, `#17`, `#19`, `#20`, `#21`), and body proportions begin drifting toward slender, long-necked Savannah/Oriental silhouettes. In `#6` (`Egyptian_Mau_134`), outdoor fence slats start reappearing in the background, and `#22` echoes the curved-back silhouette of `Egyptian_Mau_144` as an awkward arched-back standing pose.
    - [`pools/m3-ip-scale0.7/contact-sheet.jpg`](pools/m3-ip-scale0.7/contact-sheet.jpg) (`effective_steps = 30`): Increased visual rigidity and Savannah-like elongation (`#2`, `#8`, `#16`, `#22`, `#23`). Semantic background leakage intensifies: `#6` and `#21` both pull outdoor fence/balcony railings back into the scene, `#10` brings back the red collar of `Egyptian_Mau_154`, and `#12`/`#13` lock onto purple and red fabrics. Two images in the 110-image pool trigger `safety_blocked`.
    - [`pools/m3-ip-scale1.0/contact-sheet.jpg`](pools/m3-ip-scale1.0/contact-sheet.jpg) (`effective_steps = 30`): Over-conditioning degrades image quality and reliability. Image embeddings overpower the text and negative prompts, producing harsh colour casts and oversaturation (`#3` and `#18` acquire intense magenta/purple lighting), awkward head cropping (`#0`, `#4`, `#12`, `#14`, `#23`), and 6 `safety_blocked` black frames across the pool (visible at `#2` and `#8` on the contact sheet). Watermarks still do not copy verbatim, but semantic background elements (railing in `#6`/`#21`, purple/red textiles in `#12`/`#13`) strongly persist.

- **Results on validation:**

  **`img2img` strength sweep (`effective_steps`: 9, 15, 21, 27 / 30):**

  | Run | Mode / Setting | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m3-img2img-str0.3` | `img2img` (`strength=0.3`, `eff=9`) | Egyptian Mau Recall | 0.750 | 0.650 | 0.700 | 0.750 | 0.800 | **0.730 ± 0.057** |
  | `m3-img2img-str0.3` | `img2img` (`strength=0.3`, `eff=9`) | Macro-F1 | 0.893 | 0.873 | 0.899 | 0.900 | 0.893 | **0.892 ± 0.011** |
  | `m3-img2img-str0.5` | `img2img` (`strength=0.5`, `eff=15`) | Egyptian Mau Recall | 0.800 | 0.750 | 0.700 | 0.800 | 0.850 | **0.780 ± 0.057** |
  | `m3-img2img-str0.5` | `img2img` (`strength=0.5`, `eff=15`) | Macro-F1 | 0.906 | 0.899 | 0.905 | 0.906 | 0.913 | **0.906 ± 0.005** |
  | `m3-img2img-str0.7` | `img2img` (`strength=0.7`, `eff=21`) | Egyptian Mau Recall | 0.800 | 0.750 | 0.700 | 0.800 | 0.900 | **0.790 ± 0.074** |
  | `m3-img2img-str0.7` | `img2img` (`strength=0.7`, `eff=21`) | Macro-F1 | 0.906 | 0.899 | 0.905 | 0.894 | 0.925 | **0.906 ± 0.012** |
  | `m3-img2img-str0.9` | `img2img` (`strength=0.9`, `eff=27`) | Egyptian Mau Recall | 0.900 | 0.800 | 0.750 | 0.850 | 0.900 | **0.840 ± 0.065** |
  | `m3-img2img-str0.9` | `img2img` (`strength=0.9`, `eff=27`) | Macro-F1 | 0.913 | 0.906 | 0.899 | 0.912 | 0.925 | **0.911 ± 0.010** |

  **`IP-Adapter` scale sweep (`effective_steps`: 30 / 30 for all scales):**

  | Run | Mode / Setting | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m3-ip-scale0.3` | `ip-adapter` (`scale=0.3`, `eff=30`) | Egyptian Mau Recall | 0.750 | 0.750 | 0.650 | 0.850 | 0.850 | **0.770 ± 0.084** |
  | `m3-ip-scale0.3` | `ip-adapter` (`scale=0.3`, `eff=30`) | Macro-F1 | 0.893 | 0.906 | 0.891 | 0.919 | 0.925 | **0.907 ± 0.015** |
  | `m3-ip-scale0.5` | `ip-adapter` (`scale=0.5`, `eff=30`) | Egyptian Mau Recall | 0.750 | 0.750 | 0.650 | 0.750 | 0.800 | **0.740 ± 0.055** |
  | `m3-ip-scale0.5` | `ip-adapter` (`scale=0.5`, `eff=30`) | Macro-F1 | 0.905 | 0.906 | 0.892 | 0.893 | 0.919 | **0.903 ± 0.011** |
  | `m3-ip-scale0.7` | `ip-adapter` (`scale=0.7`, `eff=30`) | Egyptian Mau Recall | 0.750 | 0.750 | 0.650 | 0.750 | 0.750 | **0.730 ± 0.045** |
  | `m3-ip-scale0.7` | `ip-adapter` (`scale=0.7`, `eff=30`) | Macro-F1 | 0.905 | 0.906 | 0.892 | 0.899 | 0.912 | **0.903 ± 0.008** |
  | `m3-ip-scale1.0` | `ip-adapter` (`scale=1.0`, `eff=30`) | Egyptian Mau Recall | 0.750 | 0.750 | 0.650 | 0.750 | 0.750 | **0.730 ± 0.045** |
  | `m3-ip-scale1.0` | `ip-adapter` (`scale=1.0`, `eff=30`) | Macro-F1 | 0.893 | 0.899 | 0.904 | 0.893 | 0.906 | **0.899 ± 0.006** |

  ![Meeting 3 comparison](evidence/m3_comparison.png)

- **What I see:** Both sweeps point cleanly in the exact same direction from opposite ends of the conditioning spectrum — **moving further away from the 15 real training photos consistently helps the classifier, whereas staying close to them hurts**:
  1. **Monotonic gain as `img2img` moves away from the sources (`strength` `0.3 → 0.9`):** At `strength=0.3`, near-copy generations add only +4.0 pp validation recall over `m1-oversample` (`0.730` vs `0.690`) and virtually identical Macro-F1 (`0.892` vs `0.890`), because duplicating the same 15 poses, backgrounds, watermarks (`#2`, `#5`), and cage bars (`#6`, `#21`) acts like slightly jittered oversampling. As `strength` rises to `0.5`, `0.7`, and `0.9`, validation recall climbs monotonically (`0.730 → 0.780 → 0.790 → 0.840`) and Macro-F1 rises (`0.892 → 0.906 → 0.906 → 0.911`), peaking at `m3-img2img-str0.9` where 90% noise replacement matches `m2-base` T2I (`0.840` recall, `0.911` vs `0.910` Macro-F1).
  2. **Monotonic drop as `IP-Adapter` pulls closer to the sources (`scale` `0.3 → 1.0`):** Even the best `IP-Adapter` setting (`scale=0.3`, `0.770 ± 0.084` recall, `0.907 ± 0.015` Macro-F1) trails `m3-img2img-str0.9` and `m2-base` by 7.0 pp on validation recall. Increasing `scale` further monotonically lowers recall (`0.770 → 0.740 → 0.730 → 0.730`) and Macro-F1 (`0.907 → 0.903 → 0.903 → 0.899`) as pose diversity collapses into stiff seated portraits, proportions drift toward Savannah-like silhouettes, and over-conditioning introduces harsh colour casts (`#3`, `#18`) and `safety_blocked` failures (`6/110` at `scale=1.0`).
  3. **New poses and backgrounds beat near-copies:** Comparing the contact sheets against validation accuracy directly confirms that the classifier gains far more from **novel poses, viewpoints, and clean indoor scenes** (e.g., `m3-img2img-str0.9` `#0`, `#4`, `#6`, `#8`, `#21`, `#22`) than from faithful pixel-level or style-level copies of the 15 training photos (`m3-img2img-str0.3` and `m3-ip-scale0.7–1.0`).

- **Best run of each mode, and its test result:** Based on validation, I select **`m3-img2img-str0.9`** (best `img2img`: `0.840 ± 0.065` recall, `0.911 ± 0.010` Macro-F1) and **`m3-ip-scale0.3`** (best `ip-adapter`: `0.770 ± 0.084` recall, `0.907 ± 0.015` Macro-F1) and evaluate both on the held-out test set (240 photos):

  | Run | Method / Pool | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.467 | 0.500 | 0.567 | 0.433 | 0.600 | **0.513 ± 0.069** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.843 | 0.849 | 0.880 | 0.839 | 0.864 | **0.855 ± 0.017** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.700 | 0.667 | 0.667 | 0.700 | 0.733 | **0.693 ± 0.028** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.883 | 0.882 | 0.886 | 0.875 | 0.866 | **0.878 ± 0.008** |
  | `m1-augment-v2` | `augment` (v2: milder) | Egyptian Mau Recall | 0.633 | 0.633 | 0.667 | 0.700 | 0.667 | **0.660 ± 0.028** |
  | `m1-augment-v2` | `augment` (v2: milder) | Macro-F1 | 0.860 | 0.869 | 0.882 | 0.883 | 0.882 | **0.875 ± 0.010** |
  | `m2-base` | `synthetic` (`t2i`, `sd15`) | Egyptian Mau Recall | 0.800 | 0.733 | 0.733 | 0.733 | 0.733 | **0.747 ± 0.030** |
  | `m2-base` | `synthetic` (`t2i`, `sd15`) | Macro-F1 | 0.900 | 0.908 | 0.900 | 0.908 | 0.886 | **0.900 ± 0.009** |
  | `m3-img2img-str0.9` | `synthetic` (`img2img`, `str=0.9`, chosen) | Egyptian Mau Recall | 0.700 | 0.767 | 0.733 | 0.700 | 0.833 | **0.747 ± 0.056** |
  | `m3-img2img-str0.9` | `synthetic` (`img2img`, `str=0.9`, chosen) | Macro-F1 | 0.883 | 0.887 | 0.883 | 0.882 | 0.888 | **0.885 ± 0.002** |
  | `m3-ip-scale0.3` | `synthetic` (`ip-adapter`, `scale=0.3`, chosen) | Egyptian Mau Recall | 0.733 | 0.733 | 0.667 | 0.700 | 0.800 | **0.727 ± 0.049** |
  | `m3-ip-scale0.3` | `synthetic` (`ip-adapter`, `scale=0.3`, chosen) | Macro-F1 | 0.884 | 0.878 | 0.878 | 0.891 | 0.883 | **0.883 ± 0.005** |

- **Takeaway — answering the research question:** For a 15-photo minority class, **synthetic images should stay far from the training photos rather than close to them**. On the held-out test set, the validation ranking holds cleanly: `m3-img2img-str0.9` (`0.747 ± 0.056` recall, `0.885 ± 0.002` Macro-F1) edges out `m3-ip-scale0.3` (`0.727 ± 0.049` recall, `0.883 ± 0.005` Macro-F1), and both outperform all three Meeting 1 real-data baselines (+3.4 to +5.4 pp recall over `m1-oversample`, +21.4 to +23.4 pp over `m1-real`). Crucially, however, **neither photo-conditioned mode beats pure unconditioned text-to-image (`m2-base`)**: `m3-img2img-str0.9` merely ties `m2-base` on test Egyptian Mau recall (`0.747` vs `0.747`, with higher seed variance `0.056` vs `0.030`) while trailing on test Macro-F1 (`0.885` vs `0.900`), and `m3-ip-scale0.3` trails on both metrics. Conditioning on only 15 real photos anchors the generator to their narrow pose/background distribution (and, at low `img2img` strength, even copies watermarks and cage bars), whereas maximal freedom from the training photos (`strength=0.9` or pure T2I) supplies the genuine compositional diversity the classifier needs to generalise.

## Meeting 4 — Editing training photos

- **Question:** Does the classifier need new cats or new backgrounds?
- **Background prompts and outpainting scales tried:** Using `stable-diffusion-v1-5/stable-diffusion-inpainting` (`sd15`, `dpm` scheduler, `steps=30`, `effective_steps=30`, `guidance=7.5`, `seed=1000`, `size=512`, negative prompt `"illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs, picture frame"`), we constructed five 110-image pools across two pixel-preserving editing modes:
  - **`inpaint` (`m4-background-one`, `m4-backgrounds`):** Replaces only the background outside the Oxford-IIIT Pet segmentation trimap (`TRIMAP_PET`), then composites the original cat pixels back via `keep_cat()` with a 2-px Gaussian-blurred mask edge so the cat itself remains real and unchanged. Because `Egyptian_Mau_165` has a broken trimap (`pet_share = 0.0 < MIN_PET_SHARE = 0.02`), it is automatically skipped, leaving **14** source photos. Comparing 1 fixed background prompt against 4 diverse prompts directly tests for **background shortcut learning**.
  - **`outpaint` (`m4-outpaint-1.25`, `m4-outpaint-1.5`, `m4-outpaint-2.0`):** Shrinks each original training photo into the centre of the 512×512 canvas by factor `outpaint_scale` (`inner = round(512 / scale)` → `410`, `341`, and `256` px, reducing the original photo to `64%`, `44%`, and `25%` of the frame area), inpaints the surrounding border with an 8-px blend overlap, and pastes the inner original photo back intact via `paste_back()`. Because outpainting does not require trimaps, it uses all **15** Egyptian Mau training photos (including `Egyptian_Mau_165`).

  | Pool | Mode | Setting / Prompts | Source Photos Used | Usable / Total (`manifest.jsonl`) | `safety_blocked` |
  | --- | --- | --- | ---: | ---: | ---: |
  | `m4-background-one` | `inpaint` | 1 prompt: *"a natural photo of a spotted Egyptian Mau cat sitting on a cozy beige fabric sofa in a sunlit living room"* (`strength=1.0`) | 14 (`Egyptian_Mau_165` skipped) | 103 / 110 | 7 (`#29, #43, #50, #57, #71, #85, #101`) |
  | `m4-backgrounds` | `inpaint` | 4 cycling prompts: (1) beige fabric sofa in sunlit living room, (2) wooden windowsill overlooking a green garden, (3) patterned rug on hardwood floor, (4) outdoor stone patio surrounded by plants (`strength=1.0`) | 14 (`Egyptian_Mau_165` skipped) | 109 / 110 | 1 (`#34`) |
  | `m4-outpaint-1.25` | `outpaint` | `outpaint_scale = 1.25` (1 prompt: *"a candid natural photograph of a spotted Egyptian Mau cat in a realistic home interior, natural lighting"*) | 15 (all) | 109 / 110 | 1 (`#52`) |
  | `m4-outpaint-1.5` | `outpaint` | `outpaint_scale = 1.5` (same 1 interior prompt) | 15 (all) | 110 / 110 | 0 |
  | `m4-outpaint-2.0` | `outpaint` | `outpaint_scale = 2.0` (same 1 interior prompt) | 15 (all) | 110 / 110 | 0 |

- **Commands:**
  ```bash
  # Generation commands (executed on GPU to create pools/m4-*)
  uv run synth-generate --name m4-background-one --mode inpaint \
    --prompt "a natural photo of a spotted Egyptian Mau cat sitting on a cozy beige fabric sofa in a sunlit living room" \
    --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs, picture frame"

  uv run synth-generate --name m4-backgrounds --mode inpaint \
    --prompt "a natural photo of a spotted Egyptian Mau cat on a cozy beige fabric sofa in a sunlit living room" \
    --prompt "a natural photo of a spotted Egyptian Mau cat sitting on a wooden windowsill overlooking a green garden" \
    --prompt "a natural photo of a spotted Egyptian Mau cat resting on a patterned rug on a hardwood floor" \
    --prompt "a natural photo of a spotted Egyptian Mau cat outdoors on a stone patio surrounded by plants" \
    --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs, picture frame"

  for sc in 1.25 1.5 2.0; do
    uv run synth-generate --name m4-outpaint-$sc --mode outpaint --outpaint-scale $sc \
      --prompt "a candid natural photograph of a spotted Egyptian Mau cat in a realistic home interior, natural lighting" \
      --negative-prompt "illustration, painting, cartoon, text, watermark, multiple cats, deformed animal, extra limbs, picture frame"
  done

  # Classifier training (5 seeds each)
  uv run synth-train --name m4-background-one --method synthetic --pool m4-background-one --tag mode=inpaint --tag prompts=1
  uv run synth-train --name m4-backgrounds --method synthetic --pool m4-backgrounds --tag mode=inpaint --tag prompts=4
  for sc in 1.25 1.5 2.0; do
    uv run synth-train --name m4-outpaint-$sc --method synthetic --pool m4-outpaint-$sc --tag mode=outpaint --tag scale=$sc
  done

  # Dual final test evaluation (best inpaint + best outpaint selected on validation)
  uv run synth-test --run m4-backgrounds
  uv run synth-test --run m4-outpaint-1.25
  ```

- **Contact sheets (compared against the 15 real Egyptian Mau training photos and red mask overlays):**
  - **Cat pixel preservation & mask quality (`inpaint`):** Across both inpainting sheets, the left tile shows the red editable mask overlay (`overlay()`). Inside the unmasked cat silhouette, the original cat pixels (spots, eyes, whiskers, and pose) remain strictly untouched thanks to `keep_cat()`. At the same time, inpainting cleanly erases source background artifacts that persisted in low-strength `img2img` and all `outpaint` pools — `"Helmi"` (`#2`, `#16`), `"© Chanan"` (`#5`, `#19`), and the wire-mesh cage (`#6`, `#20`) disappear completely. Minor trimap boundary quirks remain: `#0`/`#14` (`Egyptian_Mau_104`) masks out the red collar under the chin, and `#10` (`Egyptian_Mau_154`) is such a tight face close-up that almost no background pixels are available to repaint.
  - **Inpaint pools:**
    - [`pools/m4-background-one/contact-sheet.jpg`](pools/m4-background-one/contact-sheet.jpg) (1 sofa prompt, 14 sources): Replaces every background with beige/brown living-room sofas and cushions, but suffers heavily from **coat-pattern bleeding into the background (~10–11/24, ~42–46%)** — most blatantly `#11` (the entire sofa turns into leopard-spotted fabric), `#7` and `#21` (`Egyptian_Mau_144`, where the upside-down cat's spotted torso bloats into a huge arched furry mass), `#8` and `#22` (spotted hindquarters expand outward across the sofa), `#6` and `#20` (extra spotted legs/tails bleed into the couch), `#5` (spotted pattern bleeds onto the foreground blanket), `#0`/`#14`, `#13`, and `#18`. **Second-cat / extra-head hallucinations (~3–4/24, ~13–17%)** also appear despite `multiple cats` in the negative prompt: `#1` sprouts a tiny kitten head between the cat's front legs, `#18` grows extra cat ears/head above the original head, and `#7`/`#21` warp the upside-down cat into a merged double-cat body. **Safety blocks:** `7/110` (`6.4%`) across the full pool (5 of the 7 triggered by `Egyptian_Mau_117`, plus 1 each from `Egyptian_Mau_147` and `Egyptian_Mau_121`; none fall within `#0–#23`).
    - [`pools/m4-backgrounds/contact-sheet.jpg`](pools/m4-backgrounds/contact-sheet.jpg) (4 prompts, 14 sources): Clearly improves visual scene diversity, placing the real cats onto sunlit sofas (`#0`, `#4`, `#8`, `#12`, `#16`, `#20`), wooden windowsills (`#1`, `#5`, `#9`, `#13`, `#17`, `#21`), patterned rugs/hardwood (`#2`, `#6`, `#10`, `#14`, `#18`, `#22`), and outdoor garden patios (`#3`, `#7`, `#11`, `#15`, `#19`, `#23`). **Coat-pattern bleeding drops slightly (~8–9/24, ~33–38%)** — still visible on `#7`/`#21`, `#8`/`#22`, `#6`, `#18`, `#19`, and `#0`/`#14`, whereas high-contrast outdoor greenery and wooden windowsills (`#3`, `#5`, `#9`, `#11`, `#15`, `#17`, `#23`) suppress fur-bleeding noticeably better than beige sofas. **Second-cat / extra-body hallucinations remain ~3–4/24 (~13–17%)** (`#7`/`#21`, `#18` extra head above the cat, `#16` extra furry haunch, `#20` blurred cat-like shape beneath the cat). **Safety blocks:** only `1/110` (`0.9%`, index `#34`).
  - **Outpaint sweep (`15` sources, including `Egyptian_Mau_165` at `#12`):** Because `paste_back()` restores the entire original photo inside the centre box, source watermarks (`#2`/`#17`, `#5`/`#20`) and cage bars (`#6`/`#21`) are preserved verbatim. **Second-cat hallucinations are essentially 0/24 (0%)**, and **coat-pattern bleeding is rare (~1–3/24, ~4–13%)** (e.g., `#23` spotted border at `1.25`, `#10` synthesized spotted shoulders below the face close-up at `1.5`/`2.0`, `#11` spotted cushion trim at `1.5`, `#18` spotted bedspread at `2.0`). Instead, outpainting is dominated by **framed-picture / wall-print artifacts** — especially on studio-backdrop photos — despite `picture frame` in the negative prompt:
    - [`pools/m4-outpaint-1.25/contact-sheet.jpg`](pools/m4-outpaint-1.25/contact-sheet.jpg) (`scale=1.25`, `1/110` `safety_blocked` at `#52`): **~11/24 (~46%)** of images are turned into framed pictures, wall canvases, or decorative borders (`#2` wooden frame, `#4` matted print, `#5` mounted photo on brick wall, `#7` framed mint print, `#13` holly border, `#14` black-and-white patterned frame, `#17` ornate frame, `#19` canvas on brick wall, `#20` floral frame, `#22` rattan frame, `#23` spotted frame). Natural indoor scenes (`#0`/`#15`, `#1`/`#16`, `#3`/`#18`, `#6`/`#21`, `#9`, `#10`, `#11`) extend relatively seamlessly.
    - [`pools/m4-outpaint-1.5/contact-sheet.jpg`](pools/m4-outpaint-1.5/contact-sheet.jpg) (`scale=1.5`, `0/110` `safety_blocked`): **~10/24 (~42%)** become framed pictures or wall canvases (`#2`, `#4`, `#5`, `#7`, `#14`, `#17`, `#19`, `#20`, `#22` resting on a wooden floor, plus `#13` boxed into a wicker basket). The cat is visibly smaller (`44%` area), while natural indoor scenes (`#0`/`#15`, `#1`/`#16`, `#3`/`#18`, `#6`/`#21`, `#8`/`#23`, `#9`) gain wider room context.
    - [`pools/m4-outpaint-2.0/contact-sheet.jpg`](pools/m4-outpaint-2.0/contact-sheet.jpg) (`scale=2.0`, `0/110` `safety_blocked`): **~7–8/24 (~29–33%)** become explicit wall canvases/posters (`#4` bedroom wall print with lamps, `#7` framed print on wallpaper, `#17` blue canvas next to a houseplant, `#19` canvas under a ceiling lamp, `#22` slanted wall poster), while several other studio shots (`#2`, `#5`, `#11`, `#20`) paste the rectangular source photo awkwardly onto dark armchairs/sofas with visible square seams. Crucially, at `2.0×` the real photo occupies only `25%` of the canvas (`256×256` px), making the Egyptian Mau cat tiny and low-resolution after `TRAIN_TRANSFORM` crops to `224×224`.

  **Estimated frequency of the 4 editing failure modes:**

  | Failure Mode | `m4-background-one` | `m4-backgrounds` | `m4-outpaint-1.25` | `m4-outpaint-1.5` | `m4-outpaint-2.0` |
  | --- | --- | --- | --- | --- | --- |
  | 1. Coat-pattern bleeding into background | High (~10–11/24, ~44%) | Moderate–High (~8–9/24, ~35%) | Low (~1–2/24, ~6%) | Low (~2/24, ~8%) | Low (~2–3/24, ~10%) |
  | 2. Second cat / extra head in background | Moderate (~3–4/24, ~15%) | Moderate (~3–4/24, ~15%) | None (0/24) | None (0/24) | None (0/24) |
  | 3. Framed picture / wall-print artifact | None (0/24) | None (0/24) | High (~11/24, ~46%) | High (~10/24, ~42%) | Moderate–High (~7–8/24, ~31%) |
  | 4. `safety_blocked` (full 110-image pool) | 7 / 110 (6.4%) | 1 / 110 (0.9%) | 1 / 110 (0.9%) | 0 / 110 (0.0%) | 0 / 110 (0.0%) |

- **Results on validation:**

  | Run | Mode / Setting | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m4-background-one` | `inpaint` (1 sofa prompt, 14 src) | Egyptian Mau Recall | 0.750 | 0.700 | 0.650 | 0.750 | 0.750 | **0.720 ± 0.045** |
  | `m4-background-one` | `inpaint` (1 sofa prompt, 14 src) | Macro-F1 | 0.893 | 0.880 | 0.891 | 0.887 | 0.887 | **0.888 ± 0.005** |
  | `m4-backgrounds` | `inpaint` (4 prompts, 14 src) | Egyptian Mau Recall | 0.800 | 0.700 | 0.650 | 0.750 | 0.750 | **0.730 ± 0.057** |
  | `m4-backgrounds` | `inpaint` (4 prompts, 14 src) | Macro-F1 | 0.893 | 0.880 | 0.885 | 0.881 | 0.886 | **0.885 ± 0.005** |
  | `m4-outpaint-1.25` | `outpaint` (`scale=1.25`, 15 src) | Egyptian Mau Recall | 0.650 | 0.650 | 0.650 | 0.700 | 0.750 | **0.680 ± 0.045** |
  | `m4-outpaint-1.25` | `outpaint` (`scale=1.25`, 15 src) | Macro-F1 | 0.891 | 0.880 | 0.878 | 0.880 | 0.881 | **0.882 ± 0.005** |
  | `m4-outpaint-1.5` | `outpaint` (`scale=1.5`, 15 src) | Egyptian Mau Recall | 0.700 | 0.650 | 0.550 | 0.650 | 0.800 | **0.670 ± 0.091** |
  | `m4-outpaint-1.5` | `outpaint` (`scale=1.5`, 15 src) | Macro-F1 | 0.891 | 0.867 | 0.877 | 0.880 | 0.887 | **0.880 ± 0.009** |
  | `m4-outpaint-2.0` | `outpaint` (`scale=2.0`, 15 src) | Egyptian Mau Recall | 0.700 | 0.600 | 0.600 | 0.550 | 0.650 | **0.620 ± 0.057** |
  | `m4-outpaint-2.0` | `outpaint` (`scale=2.0`, 15 src) | Macro-F1 | 0.885 | 0.866 | 0.878 | 0.859 | 0.886 | **0.875 ± 0.012** |

  ![Meeting 4 comparison](evidence/m4_comparison.png)

- **What I see:**
  1. **Inpainting beats oversampling modestly, while outpainting hurts monotonically:** Replacing backgrounds around the 14 real cats (`m4-backgrounds`: `0.730 ± 0.057` recall; `m4-background-one`: `0.720 ± 0.045` recall) lifts validation Egyptian Mau recall by +3.0 to +4.0 pp over `m1-oversample` (`0.690 ± 0.042`), while overall Macro-F1 stays essentially flat (`0.885–0.888` vs `0.890`). In contrast, every `outpaint` scale underperforms `m1-oversample` on both metrics and degrades **monotonically** as the canvas expands (`scale` `1.25 → 1.5 → 2.0`: recall drops `0.680 → 0.670 → 0.620` and Macro-F1 drops `0.882 → 0.880 → 0.875`). Outpainting gives the worst of both worlds: it preserves all original background artifacts (watermarks, cages, studio backdrops), surrounds nearly half of the images with picture-frame/wall-canvas boundaries, and shrinks the cat itself to as little as 25% of the frame area at `2.0×`, starving the classifier of fine spotted-coat detail.
  2. **Shortcut learning (`m4-background-one` vs. `m4-backgrounds`):** Using a single repeated sofa prompt (`m4-background-one`) did **not** cause a catastrophic shortcut collapse on validation (`0.720 ± 0.045` recall, `0.888 ± 0.005` Macro-F1) compared with 4 diverse prompts (`m4-backgrounds`: `0.730 ± 0.057` recall, `0.885 ± 0.005` Macro-F1) — Seeds 1–4 yield identical recall in both runs, with `m4-backgrounds` gaining +1.0 pp via Seed 0 (`0.800` vs `0.750`). Two factors prevented severe shortcutting: SD 1.5 still varies sofa colour, texture, and lighting across seeds, and the 15 real non-sofa training photos plus `TRAIN_TRANSFORM` random crops force the CNN to keep using cat features. Nevertheless, the single-prompt pool shows clear practical downsides: higher fur-bleeding into beige sofa fabrics (~44% vs ~35%), 7× more `safety_blocked` rejections (`7/110` vs `1/110`), and a persistent beige-indoor bias, making `m4-backgrounds` the cleaner and stronger inpainting pool.
  3. **Huge ceiling below new-cat generation:** Most importantly, even the best Meeting 4 editing pool (`m4-backgrounds`, `0.730` recall, `0.885` Macro-F1) trails pure new-cat generation (`m2-base`: `0.840` recall, `0.910` Macro-F1) and high-strength `img2img` (`m3-img2img-str0.9`: `0.840` recall, `0.911` Macro-F1) by **11.0 pp in validation recall** and **2.5–2.6 pp in Macro-F1**. Keeping the exact same 14 real cat silhouettes and poses caps what background editing can teach the classifier.

- **Best run of each mode, and its test result:** Based on validation, I select **`m4-backgrounds`** (best `inpaint`: `0.730 ± 0.057` recall, `0.885 ± 0.005` Macro-F1, `109/110` usable) and **`m4-outpaint-1.25`** (best `outpaint`: `0.680 ± 0.045` recall, `0.882 ± 0.005` Macro-F1, lowest seed variance) and evaluate both on the held-out test set (240 photos):

  | Run | Method / Pool | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | `real` (imbalanced) | Egyptian Mau Recall | 0.467 | 0.500 | 0.567 | 0.433 | 0.600 | **0.513 ± 0.069** |
  | `m1-real` | `real` (imbalanced) | Macro-F1 | 0.843 | 0.849 | 0.880 | 0.839 | 0.864 | **0.855 ± 0.017** |
  | `m1-oversample` | `oversample` (+55 copies) | Egyptian Mau Recall | 0.700 | 0.667 | 0.667 | 0.700 | 0.733 | **0.693 ± 0.028** |
  | `m1-oversample` | `oversample` (+55 copies) | Macro-F1 | 0.883 | 0.882 | 0.886 | 0.875 | 0.866 | **0.878 ± 0.008** |
  | `m1-augment-v2` | `augment` (v2: milder) | Egyptian Mau Recall | 0.633 | 0.633 | 0.667 | 0.700 | 0.667 | **0.660 ± 0.028** |
  | `m1-augment-v2` | `augment` (v2: milder) | Macro-F1 | 0.860 | 0.869 | 0.882 | 0.883 | 0.882 | **0.875 ± 0.010** |
  | `m2-base` | `synthetic` (`t2i`, `sd15`) | Egyptian Mau Recall | 0.800 | 0.733 | 0.733 | 0.733 | 0.733 | **0.747 ± 0.030** |
  | `m2-base` | `synthetic` (`t2i`, `sd15`) | Macro-F1 | 0.900 | 0.908 | 0.900 | 0.908 | 0.886 | **0.900 ± 0.009** |
  | `m3-img2img-str0.9` | `synthetic` (`img2img`, `str=0.9`) | Egyptian Mau Recall | 0.700 | 0.767 | 0.733 | 0.700 | 0.833 | **0.747 ± 0.056** |
  | `m3-img2img-str0.9` | `synthetic` (`img2img`, `str=0.9`) | Macro-F1 | 0.883 | 0.887 | 0.883 | 0.882 | 0.888 | **0.885 ± 0.002** |
  | `m3-ip-scale0.3` | `synthetic` (`ip-adapter`, `scale=0.3`) | Egyptian Mau Recall | 0.733 | 0.733 | 0.667 | 0.700 | 0.800 | **0.727 ± 0.049** |
  | `m3-ip-scale0.3` | `synthetic` (`ip-adapter`, `scale=0.3`) | Macro-F1 | 0.884 | 0.878 | 0.878 | 0.891 | 0.883 | **0.883 ± 0.005** |
  | `m4-backgrounds` | `synthetic` (`inpaint`, 4 prompts, chosen) | Egyptian Mau Recall | 0.767 | 0.733 | 0.667 | 0.767 | 0.767 | **0.740 ± 0.043** |
  | `m4-backgrounds` | `synthetic` (`inpaint`, 4 prompts, chosen) | Macro-F1 | 0.879 | 0.874 | 0.886 | 0.891 | 0.875 | **0.881 ± 0.008** |
  | `m4-outpaint-1.25` | `synthetic` (`outpaint`, `scale=1.25`, chosen) | Egyptian Mau Recall | 0.633 | 0.667 | 0.700 | 0.600 | 0.733 | **0.667 ± 0.053** |
  | `m4-outpaint-1.25` | `synthetic` (`outpaint`, `scale=1.25`, chosen) | Macro-F1 | 0.848 | 0.869 | 0.886 | 0.860 | 0.874 | **0.868 ± 0.014** |

- **Takeaway — answering the research question:** **The classifier primarily needs new cats (new poses, viewpoints, and individuals), not just new backgrounds.** On the held-out test set, the validation ranking holds cleanly:
  - **New backgrounds around full-scale real cats (`m4-backgrounds`) do help over classical baselines**, lifting test Egyptian Mau recall to **`0.740 ± 0.043`** (+4.7 pp over `m1-oversample`, +22.7 pp over `m1-real`, and +1.3 pp over `m3-ip-scale0.3`) with Macro-F1 **`0.881 ± 0.008`** (+0.3 pp over `m1-oversample`). Erasing source watermarks, cages, and studio backdrops reduces background memorisation.
  - **Canvas-expanding outpainting (`m4-outpaint-1.25`) fails**, falling below `m1-oversample` on both test recall (`0.667 ± 0.053` vs `0.693 ± 0.028`, -2.6 pp) and test Macro-F1 (`0.868 ± 0.014` vs `0.878 ± 0.008`, -1.0 pp) due to subject shrinking and picture-frame artifacts.
  - **Crucially, background replacement still falls short of generating genuinely new cats:** `m4-backgrounds` trails `m2-base` (T2I) on test recall (`0.740 ± 0.043` vs `0.747 ± 0.030`) and drops **1.9 pp on overall 8-breed test Macro-F1** (`0.881 ± 0.008` vs `0.900 ± 0.009`), while also slightly trailing `m3-img2img-str0.9` (`0.747` recall, `0.885` Macro-F1) — and trailing both by 11.0 pp on validation recall. With only 14–15 real cats available, varying the background alone cannot supply the pose, framing, and coat-pattern diversity that full synthetic cats provide.

## Final comparison

- **Runs chosen in Meetings 1–4:** Across all four meetings, eight runs were selected strictly on the validation split (160 photos, 20 per breed) before running `synth-test` on the held-out test split (240 photos, 30 per breed), each using a fixed budget of +55 added Egyptian Mau training examples (except `m1-real`) and 5 seeds (`0–4`):
  - **Meeting 1 (Real-data baselines):**
    - `m1-real` — imbalanced real-data baseline (`15` Egyptian Mau training photos; validation `0.500 ± 0.079` recall, `0.860 ± 0.012` Macro-F1).
    - `m1-oversample` — uniform deterministic repetition (+55 copies; strongest real-data baseline on validation: `0.690 ± 0.042` recall, `0.890 ± 0.014` Macro-F1).
    - `m1-augment-v2` — milder pre-transform augmentation (`RandomHorizontalFlip`, `RandomRotation(8°)`, mild `ColorJitter`), chosen over stronger `m1-augment` after ablation improved validation recall (`0.670 ± 0.076` vs `0.650 ± 0.061`) and Macro-F1 (`0.889 ± 0.018` vs `0.877 ± 0.013`).
  - **Meeting 2 (Text-to-image generation):**
    - `m2-base` — unconditioned `sd15` (`steps=30`, `guidance=7.5`, `dpm`, 2 alternating prompts), chosen for tying the highest validation recall (`0.840 ± 0.042`) and Macro-F1 (`0.910 ± 0.022`) while avoiding the structural deformations of `m2-steps10`, the oversaturation of `m2-guidance15`, and the compositional mode collapse of `m2-sdxl-turbo`.
  - **Meeting 3 (Generation from training photos):**
    - `m3-img2img-str0.9` — best `img2img` setting (`strength=0.9`, `effective_steps=27`), chosen as the peak of a monotonic validation sweep (`0.840 ± 0.065` recall, `0.911 ± 0.010` Macro-F1).
    - `m3-ip-scale0.3` — best `IP-Adapter` setting (`scale=0.3`, `effective_steps=30`), chosen as the peak of the `IP-Adapter` sweep (`0.770 ± 0.084` recall, `0.907 ± 0.015` Macro-F1).
  - **Meeting 4 (Pixel-preserving editing of training photos):**
    - `m4-backgrounds` — best `inpaint` pool (4 diverse background prompts, 14 valid trimap sources), chosen over single-prompt `m4-background-one` for higher validation recall (`0.730 ± 0.057` vs `0.720 ± 0.045`), lower fur-bleeding, and 7× fewer safety blocks (`1/110` vs `7/110`).
    - `m4-outpaint-1.25` — best `outpaint` setting (`outpaint_scale=1.25`, all 15 sources), chosen as the top of the monotonically degrading outpainting sweep (`0.680 ± 0.045` recall, `0.882 ± 0.005` Macro-F1).

- **Results:**

  **Table 1 — Held-out test set results across all 8 chosen runs (`runs/*/test-results.json`, 240 test photos, 30 per breed):**

  | Run | Meeting / Mode | Metric | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Test Mean ± SD |
  | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m1-real` | M1: `real` (imbalanced) | Egyptian Mau Recall | 0.467 | 0.500 | 0.567 | 0.433 | 0.600 | **0.513 ± 0.069** |
  | `m1-real` | M1: `real` (imbalanced) | Macro-F1 | 0.843 | 0.849 | 0.880 | 0.839 | 0.864 | **0.855 ± 0.017** |
  | `m1-oversample` | M1: `oversample` (+55 copies) | Egyptian Mau Recall | 0.700 | 0.667 | 0.667 | 0.700 | 0.733 | **0.693 ± 0.028** |
  | `m1-oversample` | M1: `oversample` (+55 copies) | Macro-F1 | 0.883 | 0.882 | 0.886 | 0.875 | 0.866 | **0.878 ± 0.008** |
  | `m1-augment-v2` | M1: `augment` (v2: milder) | Egyptian Mau Recall | 0.633 | 0.633 | 0.667 | 0.700 | 0.667 | **0.660 ± 0.028** |
  | `m1-augment-v2` | M1: `augment` (v2: milder) | Macro-F1 | 0.860 | 0.869 | 0.882 | 0.883 | 0.882 | **0.875 ± 0.010** |
  | `m2-base` | M2: `t2i` (`sd15`, g=7.5, s=30) | Egyptian Mau Recall | 0.800 | 0.733 | 0.733 | 0.733 | 0.733 | **0.747 ± 0.030** |
  | `m2-base` | M2: `t2i` (`sd15`, g=7.5, s=30) | Macro-F1 | 0.900 | 0.908 | 0.900 | 0.908 | 0.886 | **0.900 ± 0.009** |
  | `m3-img2img-str0.9` | M3: `img2img` (`str=0.9`, `eff=27`) | Egyptian Mau Recall | 0.700 | 0.767 | 0.733 | 0.700 | 0.833 | **0.747 ± 0.056** |
  | `m3-img2img-str0.9` | M3: `img2img` (`str=0.9`, `eff=27`) | Macro-F1 | 0.883 | 0.887 | 0.883 | 0.882 | 0.888 | **0.885 ± 0.002** |
  | `m3-ip-scale0.3` | M3: `ip-adapter` (`scale=0.3`, `eff=30`) | Egyptian Mau Recall | 0.733 | 0.733 | 0.667 | 0.700 | 0.800 | **0.727 ± 0.049** |
  | `m3-ip-scale0.3` | M3: `ip-adapter` (`scale=0.3`, `eff=30`) | Macro-F1 | 0.884 | 0.878 | 0.878 | 0.891 | 0.883 | **0.883 ± 0.005** |
  | `m4-backgrounds` | M4: `inpaint` (4 prompts, 14 src) | Egyptian Mau Recall | 0.767 | 0.733 | 0.667 | 0.767 | 0.767 | **0.740 ± 0.043** |
  | `m4-backgrounds` | M4: `inpaint` (4 prompts, 14 src) | Macro-F1 | 0.879 | 0.874 | 0.886 | 0.891 | 0.875 | **0.881 ± 0.008** |
  | `m4-outpaint-1.25` | M4: `outpaint` (`scale=1.25`, 15 src) | Egyptian Mau Recall | 0.633 | 0.667 | 0.700 | 0.600 | 0.733 | **0.667 ± 0.053** |
  | `m4-outpaint-1.25` | M4: `outpaint` (`scale=1.25`, 15 src) | Macro-F1 | 0.848 | 0.869 | 0.886 | 0.860 | 0.874 | **0.868 ± 0.014** |

  **Table 2 — Paired seed-by-seed test differences (seeds 0–4) of synthetic methods vs. real-data baselines (`synthetic − baseline`, W/T/L = wins / ties / losses across 5 seeds):**

  | Synthetic Run | Metric | vs. `m1-oversample`: Mean Δ (Range) | vs. `m1-oversample`: W/T/L | vs. `m1-augment-v2`: Mean Δ (Range) | vs. `m1-augment-v2`: W/T/L |
  | --- | --- | ---: | :---: | ---: | :---: |
  | `m2-base` | Egyptian Mau Recall | **+0.053** (+0.000 to +0.100) | **4 / 1 / 0** | **+0.087** (+0.033 to +0.167) | **5 / 0 / 0** |
  | `m2-base` | Macro-F1 | **+0.022** (+0.014 to +0.033) | **5 / 0 / 0** | **+0.025** (+0.005 to +0.040) | **5 / 0 / 0** |
  | `m3-img2img-str0.9` | Egyptian Mau Recall | **+0.053** (+0.000 to +0.100) | 3 / 2 / 0 | **+0.087** (+0.000 to +0.167) | 4 / 1 / 0 |
  | `m3-img2img-str0.9` | Macro-F1 | +0.006 (-0.003 to +0.021) | 4 / 0 / 1 | +0.009 (-0.001 to +0.023) | 4 / 0 / 1 |
  | `m3-ip-scale0.3` | Egyptian Mau Recall | +0.033 (+0.000 to +0.067) | 3 / 2 / 0 | +0.067 (+0.000 to +0.133) | 3 / 2 / 0 |
  | `m3-ip-scale0.3` | Macro-F1 | +0.004 (-0.008 to +0.017) | 3 / 0 / 2 | +0.007 (-0.005 to +0.023) | 4 / 0 / 1 |
  | `m4-backgrounds` | Egyptian Mau Recall | +0.047 (+0.000 to +0.067) | **4 / 1 / 0** | +0.080 (+0.000 to +0.133) | 4 / 1 / 0 |
  | `m4-backgrounds` | Macro-F1 | +0.003 (-0.008 to +0.017) | 2 / 0 / 3 | +0.006 (-0.007 to +0.019) | 4 / 0 / 1 |
  | `m4-outpaint-1.25` | Egyptian Mau Recall | -0.027 (-0.100 to +0.033) | 1 / 2 / 2 | +0.007 (-0.100 to +0.067) | 3 / 1 / 1 |
  | `m4-outpaint-1.25` | Macro-F1 | -0.011 (-0.034 to +0.008) | 2 / 0 / 3 | -0.008 (-0.023 to +0.004) | 1 / 0 / 4 |

  **Table 3 — Generation cost, failure rates (`pools/*/manifest.jsonl`), and dominant visual artifacts (110-image pools):**

  | Pool | Measured GPU Time (`manifest.jsonl`) | Ref. GPU Time (`README.md`, RTX 5070 Ti) | Peak VRAM | `safety_blocked` | Dominant Visual Failure Modes (Contact Sheets, `#0–#23`) |
  | --- | --- | --- | ---: | ---: | --- |
  | `m2-base` | 8.53 min (4.65 s/img, Tesla T4) | ~3 min | 3.2 GB | 1 / 110 (0.9%) | Occasional coat-pattern drift (Bengal-like rosettes/stripes), rare headless crop (`#5`) and macro eye glow (`#0`, `#12`); ~15–20% flawed |
  | `m3-img2img-str0.9` | 3.56 min (1.94 s/img, NVIDIA L4) | ~2.7–3 min (`eff=27`) | 3.2 GB | 1 / 110 (0.9%) | Cleanest photo-conditioned pool; watermarks and cages erased; occasional close-up cropping or slight coat-pattern drift |
  | `m3-ip-scale0.3` | 3.92 min (2.14 s/img, NVIDIA L4) | ~3 min (+3 GB adapter) | 4.4 GB | 0 / 110 (0.0%) | Subtle semantic colour/fabric leakage (`#12` purple floor, `#13` red fabric); higher scales degrade into stiff poses & `6/110` blocks |
  | `m4-backgrounds` | 3.81 min (2.08 s/img, NVIDIA L4) | ~3 min (inpaint ckpt) | 3.2 GB | 1 / 110 (0.9%) | High coat-pattern bleeding into background (~35%), second-cat/extra-head hallucinations (~15%), skips `Egyptian_Mau_165` (broken trimap) |
  | `m4-outpaint-1.25` | 3.83 min (2.09 s/img, NVIDIA L4) | ~3 min (inpaint ckpt) | 3.2 GB | 1 / 110 (0.9%) | Severe framed-picture / wall-print artifacts (~46%), preserves source watermarks & cages verbatim, shrinks cat to 64% frame area |

  ![Final test comparison](evidence/final_comparison.png)

- **Did the validation ranking hold on the test photos?**

  | Run | Val Recall (Rank) | Test Recall (Rank) | Δ Val→Test | Val Macro-F1 (Rank) | Test Macro-F1 (Rank) | Δ Val→Test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | `m2-base` | 0.840 ± 0.042 (T-#1) | **0.747 ± 0.030 (T-#1)** | -0.093 | 0.910 ± 0.022 (#2) | **0.900 ± 0.009 (#1)** | -0.010 |
  | `m3-img2img-str0.9` | 0.840 ± 0.065 (T-#1) | **0.747 ± 0.056 (T-#1)** | -0.093 | 0.911 ± 0.010 (#1) | 0.885 ± 0.002 (#2) | -0.026 |
  | `m4-backgrounds` | 0.730 ± 0.057 (#4) | 0.740 ± 0.043 (#3) | +0.010 | 0.885 ± 0.005 (#6) | 0.881 ± 0.008 (#4) | -0.004 |
  | `m3-ip-scale0.3` | 0.770 ± 0.084 (#3) | 0.727 ± 0.049 (#4) | -0.043 | 0.907 ± 0.015 (#3) | 0.883 ± 0.005 (#3) | -0.024 |
  | `m1-oversample` | 0.690 ± 0.042 (#5) | 0.693 ± 0.028 (#5) | +0.003 | 0.890 ± 0.014 (#4) | 0.878 ± 0.008 (#5) | -0.012 |
  | `m4-outpaint-1.25` | 0.680 ± 0.045 (#6) | 0.667 ± 0.053 (#6) | -0.013 | 0.882 ± 0.005 (#7) | 0.868 ± 0.014 (#7) | -0.014 |
  | `m1-augment-v2` | 0.670 ± 0.076 (#7) | 0.660 ± 0.028 (#7) | -0.010 | 0.889 ± 0.018 (#5) | 0.875 ± 0.010 (#6) | -0.014 |
  | `m1-real` | 0.500 ± 0.079 (#8) | 0.513 ± 0.069 (#8) | +0.013 | 0.860 ± 0.012 (#8) | 0.855 ± 0.017 (#8) | -0.005 |

  **Mostly yes — the macro-level ordering held cleanly, with three instructive shifts:**
  1. **Broad tier preservation:** On Egyptian Mau Recall, **6 of 8 positions are identical** between validation and test. The four genuine-diversity synthetic methods (`m2-base`, `m3-img2img-str0.9`, `m4-backgrounds`, `m3-ip-scale0.3`) stay cleanly above all real-data baselines (`m1-oversample`, `m1-augment-v2`, `m1-real`), while `m4-outpaint-1.25` remains stuck below `m1-oversample` on both splits.
  2. **Why `m2-base` pulled decisively ahead of `m3-img2img-str0.9` on test Macro-F1 and stability:** On validation, `m2-base` and `m3-img2img-str0.9` were virtually indistinguishable (`0.840` recall each; `0.910` vs `0.911` Macro-F1). On test, they still tie on mean Egyptian Mau recall (`0.747`), but `m2-base` achieves nearly half the seed variance (`SD 0.030` vs `0.056`, with every seed ≥ `0.733`) and opens a clear **+1.5 pp lead on Macro-F1** (`0.900 ± 0.009` vs `0.885 ± 0.002`). Per-breed test recall explains why: `m2-base` lifts average recall across the **other 7 breeds** to `0.923` (including `0.920` on the visually similar Bengal breed), compared with `0.905` for `m3-img2img-str0.9` and `0.906` for `m1-oversample`. Pure T2I samples separate Egyptian Mau from look-alike breeds more cleanly without pulling borderline Bengals into the Egyptian Mau class.
  3. **Why `m4-backgrounds` moved ahead of `m3-ip-scale0.3` on test:** `m4-backgrounds` rose from #4 to #3 on test recall (`0.730 → 0.740`, overtaking `m3-ip-scale0.3` at `0.770 → 0.727`) and from #6 to #4 on Macro-F1 (`0.881`, edging past `m1-oversample`'s `0.878`). Because `m4-backgrounds` keeps the real cat pixels intact while stripping out source watermarks, cages, and studio backdrops, it had zero validation optimism (`+1.0 pp` val→test), whereas `m3-ip-scale0.3` showed mild semantic colour leakage and higher seed variance. However, `m4-backgrounds` still trails `m2-base` by **1.9 pp on Macro-F1** (`0.881` vs `0.900`), partly because Bengal test recall drops to `0.880` (vs `0.920` for `m2-base`).
  4. **Small-sample noise and winner's curse:** With only **20 validation** and **30 test** Egyptian Mau photos, **a single misclassified photo shifts recall by 5.0 pp on validation and 3.33 pp on test**. Selecting the top pools from 17 candidate runs on 20 validation photos naturally induces regression to the mean (`m2-base` and `m3-img2img-str0.9` both drop `-9.3 pp` from `0.840` val to `0.747` test, whereas the unselected real baselines change by ≤ `1.3 pp`). Likewise, the `1.3 pp` gap between `m4-backgrounds` (`0.740`) and `m3-ip-scale0.3` (`0.727`) corresponds to just **0.4 test photos** on average — well within small-sample noise.

- **Five synthesis questions:**
  1. **Does any synthetic method beat oversampling and augmentation on the test photos?**
     Yes — **`m2-base` (T2I) beats both real-data baselines convincingly and consistently**, and three other synthetic methods (`m3-img2img-str0.9`, `m4-backgrounds`, `m3-ip-scale0.3`) also beat them on Egyptian Mau recall with smaller Macro-F1 gains. Paired seed-by-seed against `m1-oversample`, `m2-base` gains **+5.3 pp** on test recall (`0.747` vs `0.693`, **4 wins / 1 tie / 0 losses**, range `0.0 to +10.0 pp`) and **+2.2 pp** on test Macro-F1 (`0.900` vs `0.878`, **5 / 0 / 0**, range `+1.4 to +3.3 pp`). Against `m1-augment-v2`, `m2-base` wins **5 / 0 / 0** on both recall (**+8.7 pp**, `+3.3 to +16.7 pp`) and Macro-F1 (**+2.5 pp**, `+0.5 to +4.0 pp`). By contrast, `m4-outpaint-1.25` loses to `m1-oversample` on both metrics (`-2.7 pp` recall, `-1.1 pp` Macro-F1).
  2. **Which generation setting mattered most in Meeting 2, and why?**
     **Model architecture + compositional diversity (`sd15` with 2 varied prompts vs. `sdxl-turbo` with 1 close-up prompt)** mattered by far the most. Switching to `m2-sdxl-turbo` produced the sharpest, most photorealistic faces on the contact sheet, yet dropped validation recall by **-17.0 pp** (`0.840 → 0.670`) and Macro-F1 by **-2.9 pp** (`0.910 → 0.881`, below `m1-oversample`) because 4-step `guidance=0.0` generation collapsed onto nearly identical tight frontal face crops. By comparison, doubling guidance (`7.5 → 15.0`) caused a moderate **-4.0 pp** recall drop (`0.840 → 0.800`) from oversaturated neon eyes and harsh contrast, while cutting DPM steps (`30 → 10`) had **0.0 pp** impact on validation recall (`0.840`) despite visibly worse anatomical deformities. For EfficientNet-B0, **pose, framing, and scene diversity outweigh per-image photorealism**.
  3. **How close to the real photos should synthetic images be?**
     **Far from the 15 training photos — not close.** Both Meeting 3 sweeps converged on the exact same conclusion from opposite directions: moving *away* from the source photos in `img2img` (`strength` `0.3 → 0.5 → 0.7 → 0.9`) monotonically increased validation recall (`0.730 → 0.780 → 0.790 → 0.840`) and Macro-F1 (`0.892 → 0.906 → 0.906 → 0.911`), while pulling *closer* in `IP-Adapter` (`scale` `0.3 → 0.5 → 0.7 → 1.0`) monotonically decreased recall (`0.770 → 0.740 → 0.730 → 0.730`) and Macro-F1 (`0.907 → 0.903 → 0.903 → 0.899`). Near-copy generations (`strength=0.3`) preserve source watermarks (`"Helmi"`, `"© Chanan"`), cage bars, and identical poses, behaving like expensive oversampling. Maximum freedom (`m2-base` pure T2I, followed by `m3-img2img-str0.9`) supplies the novel poses and viewpoints that the 15 real photos lack.
  4. **Does the classifier need new cats or new backgrounds?**
     **Primarily new cats (new poses, viewpoints, and individuals); new backgrounds help only partially.** Replacing backgrounds around the 14 real cats (`m4-backgrounds`) does beat `m1-oversample` on test recall (`0.740` vs `0.693`, `+4.7 pp`, 4/1/0 seeds) by breaking background memorization (watermarks, cages, studio backdrops), whereas shrinking the photo via `m4-outpaint-1.25` fails (`0.667` recall, `0.868` Macro-F1). Yet `m4-backgrounds` still trails `m2-base` by **11.0 pp on validation recall** (`0.730` vs `0.840`) and **1.9 pp on test Macro-F1** (`0.881` vs `0.900`, losing 3/5 seeds to `m1-oversample` on Macro-F1). With only 14–15 real cats, repainting the surroundings cannot substitute for genuinely new cat poses and coat variations.
  5. **What does each method cost in generation time and failed images?**
     All five chosen SD 1.5 pools cost roughly **~3 minutes per 110-image pool** on the reference RTX 5070 Ti (~3.6–3.9 min measured on NVIDIA L4; 8.53 min for `m2-base` on the slower Tesla T4) and **3.2 GB peak VRAM** (except `IP-Adapter`, which needs **4.4 GB VRAM** plus a ~3 GB extra adapter download; `inpaint`/`outpaint` require a separate ~3 GB inpainting checkpoint and, for `inpaint`, pixel-level segmentation trimaps). Hard `safety_blocked` rejections are low across the chosen pools (`0–1 / 110`, `0.0–0.9%`), though poorly tuned variants spike sharply (`6/110 = 5.5%` at `m3-ip-scale1.0`, `7/110 = 6.4%` at `m4-background-one`). **Visual failure rates**, however, differ dramatically: `m4-outpaint-1.25` turns ~46% of images into framed wall prints, and `m4-backgrounds` suffers ~35% fur-bleeding and ~15% second-cat hallucinations (plus losing `Egyptian_Mau_165` to a broken trimap), whereas `m2-base` and `m3-img2img-str0.9` have no mask/adapter overhead and ~15–20% minor visual artifacts that do not harm CNN training.

- **Recommendation:**
  - **Result:** Unconditioned SD 1.5 text-to-image (`m2-base`) is the clear winner on the held-out test set: it lifts Egyptian Mau recall from `0.513 ± 0.069` (`m1-real`) and `0.693 ± 0.028` (`m1-oversample`) to **`0.747 ± 0.030`** (+5.3 pp over oversampling, 4W/1T/0L; +8.7 pp over augmentation, 5W/0T/0L), while simultaneously delivering the highest overall 8-breed Macro-F1 of **`0.900 ± 0.009`** (+2.2 pp over oversampling, 5W/0T/0L; +1.5 pp over the runner-up `m3-img2img-str0.9`) and improving recall on the other seven breeds (`0.923`).
  - **Uncertainty:** Evaluation rests on **30 test photos per breed** (where 1 photo = `3.33 pp`), so recall differences of 1–2 percentage points between the top three synthetic methods (`m2-base` `0.747`, `m3-img2img-str0.9` `0.747`, `m4-backgrounds` `0.740`) are within single-photo sampling noise, and the `-9.3 pp` val→test drop (`0.840 → 0.747`) shows that validation-selected recall overstates true generalization. What makes `m2-base` stand out statistically is its **zero-loss consistency across all 5 seeds** on both metrics and its **1.5–1.9 pp lead on 240-photo Macro-F1** (where 1 photo = `0.42 pp`, making the Macro-F1 separation much tighter).
  - **Trade-off:** Compared with zero-cost `m1-oversample`, `m2-base` adds ~3 min of one-time GPU generation (3.2 GB VRAM), requires careful prompt/guidance tuning (avoiding high guidance or single-framing mode collapse), and produces ~1% `safety_blocked` frames plus ~15–20% visually imperfect cats. Unlike `IP-Adapter` or `inpaint`, it needs **no extra adapters, no segmentation masks, and no conditioning on the 15 training photos**, avoiding watermark/cage leakage and mask-boundary fur bleeding.
  - **Decision:**
    - **USE** unconditioned text-to-image (`m2-base`, SD 1.5, moderate guidance `7.5`, multi-prompt scene diversity) to augment severely underrepresented visual classes when the base diffusion model already knows the target concept.
    - **REVISE** photo-conditioned (`m3-img2img-str0.9`, `m3-ip-scale0.3`) and background-inpainting (`m4-backgrounds`) pipelines before deploying them here: they beat classical baselines on recall but add pipeline complexity, artifacts, and lower Macro-F1 than plain T2I; they are worth revising only for specialized domains unknown to T2I models (or combined with T2I in a hybrid pool with cleaner masks/filtering).
    - **REJECT** canvas-expanding outpainting (`m4-outpaint-*`), low-strength `img2img` (`≤0.5`), high-scale `IP-Adapter` (`≥0.7`), and single-prompt close-up `sdxl-turbo`, all of which underperform or fail to justify their compute cost over simple oversampling.
