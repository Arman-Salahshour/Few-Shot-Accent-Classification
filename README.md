# Few-Shot Accent Classification

Can you recognise the accent of a new speaker (Persian, Italian or Chinese) after hearing at most 20 speakers of each? The hard part is statistical: each accent gives 224 to 324 audio windows in a 768-dimensional embedding space, too few to estimate how its voices vary. We borrow that information from 579 native-English speakers through a Bayesian prior, and learn only what is specific to each accent from the small sample.

Group project for Statistical Machine Learning, Sapienza University of Rome, 2026. We compared two methods. **I planned the roadmap for both and built the first, Bayesian covariance shrinkage, which gave the best result.** Team: Salahshour, Bonnani, Qian, Rabbani.

## Results

Tested on 12 speakers we recorded ourselves (4 per accent), none of them in the training data. Mean ± std over 5 random draws of training speakers:

| Model | Speaker accuracy | Macro-F1 |
|---|---|---|
| **Method 1: Bayesian covariance shrinkage** | **0.667 ± 0.059** | **0.667** |
| Method 2: Gaussian Process (RBF) | 0.583 ± 0.059 | 0.582 |
| Chance | 0.333 | |

One speaker is worth 0.083 accuracy here, so the gap between the models is about one speaker. Persian was recognised best (F1 0.75) and Chinese worst (F1 0.61), mostly because Chinese speakers were taken for Italian.

**Does the English prior help?** I replaced it with a small identity matrix and kept everything else the same:

![Accuracy against training speakers per accent, with and without the prior](assets/few_shot_curve.png)

With the prior, accuracy climbs from 0.500 at 3 speakers per accent to 0.783 at 20. Without it, accuracy stalls below 0.6. With a single speaker the prior does not help (0.400 against 0.458).

The curve uses archive speakers that were also used for tuning, so it measures the effect of the prior. The 0.667 above is the test result.

## How It Works

![Pipeline: shared speech features feed Method 1 (PCA and covariance shrinkage with an English prior) and Method 2 (Gaussian Process with an RBF kernel), then window results are averaged per speaker](assets/method_overview.png)

- **Features:** each window is averaged into one 768-d vector. No network is trained.
- **Gender removal:** gender separated the voices more than accent did, so we estimate the male-female direction and project it out.
- **Method 1, Bayesian covariance shrinkage:** reduce to 300 dimensions with PCA, model each accent as a Gaussian, and repair its covariance with a prior.
- **Method 2, Gaussian Process:** skip the covariance and classify by similarity between windows, using an RBF kernel.
- **Decision:** window probabilities are averaged into one decision per speaker.
- **Evaluation:** training and test sets never share a speaker.

## My Contribution

I planned the roadmap for both methods and built Method 1.

**The roadmap.** Both methods answer the same problem, too few samples for the number of dimensions, from opposite sides. Method 1 estimates the covariance and stabilises it with a prior. Method 2 avoids estimating it and works with similarities between samples. Testing both on the same speakers shows which strategy suits this little data.

**The problem in Method 1.** A Gaussian classifier needs the inverse of each accent's covariance. Even after PCA, that is about 45,000 values to estimate from a few hundred windows, and for Italian and Persian the matrix is still singular.

**The idea.** A mean can be estimated from little data, but a covariance cannot. So each accent keeps its own mean, and its covariance is pulled toward the one measured on native-English speech, following the Inverse-Wishart conjugate prior:

```
Σ_accent = λ Σ_English + (1 − λ) S_accent,    λ = ν / (ν + N)
```

`S_accent` is the sample covariance, `N` the number of windows and `ν` the strength of the prior. The assumption is that accented and native speakers vary in similar ways, even if their averages differ.

**What I found.** The best setting was `ν = 1200`, which makes each covariance 79 to 84% prior. The data mainly tells the model where an accent sits, and the prior supplies its shape.

**What I built.** The [Method 1 classifier](src/accent_clf/models/shrinkage.py), the tuning of PCA size, prior strength and number of speakers, and the experiment above that tests the prior.

## Limitations

- Twelve test speakers is a small test set, so the scores are uncertain.
- Averaging over time discards rhythm, which carries part of an accent.
- Accuracy drops from 0.783 on archive speakers to 0.667 on our own recordings, which suggests that recording conditions matter.

More detail in the [report](reports/report.pdf) and the [original notebook](notebooks/exploration.ipynb).
