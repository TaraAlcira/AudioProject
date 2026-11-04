# experiments

The exploratory work behind the claims in the write-up. These are not part
of the pipeline and nothing in `scripts/` depends on them. They are here so
the reasoning is checkable rather than taken on trust.

Each resolves its paths relative to the repo root, so run them from anywhere
in the checkout.

| Script | Question it answered |
|---|---|
| `pitch_contrast_test.py` | Do within-speaker pitch contrasts carry any diagnostic signal at all? First pass, 51 contrast features, 6-class UAR 0.257 against a chance level of 0.167. |
| `contrast_vs_static_control.py` | The control for the above. The first test changed two things at once (unit of analysis and feature type), so this holds the unit fixed and compares static, contrast, and both on identical folds. This is the experiment that justified the rebuild. |
| `which_contrasts_matter.py` | Which contrasts drive the gain. Splits roughly evenly between F0 control and the cost-of-pitch-change family, with EGG contact-quotient shift in every hard pair. |
| `merge_test.py` | Two questions: does merging the functional trio help, and is class imbalance the limiting factor? Answers: no and no. |
| `uar_compare.py` | Six-class UAR, pre-EGG against EGG-enriched, on the full 10x5 grouped CV. |

## Results

`contrast_vs_static_control.csv` is the decisive one:

| Pair | Static only | Contrast only | Both | Gain |
|---|---|---|---|---|
| hyperfunctional vs psychogenic | 0.469 | 0.574 | 0.576 | +0.107 |
| functional vs psychogenic | 0.494 | 0.521 | 0.530 | +0.036 |
| functional vs hyperfunctional | 0.457 | 0.486 | 0.472 | +0.014 |
| laryngitis vs healthy | 0.798 | 0.664 | 0.803 | +0.005 |
| paralysis vs healthy | 0.908 | 0.803 | 0.922 | +0.014 |

The asymmetry is the point. The contrasts lift the two hardest pairs
substantially and add almost nothing to the pairs that already separated. If
they were simply giving the model more room to overfit, every pair would
have crept upward.

`merge_test_results.json` holds the merge and class-balance results.
Training on merged labels (0.442) is worse than training on six classes and
collapsing the predictions when scoring (0.461), so merging only flatters
the metric. Note that a 4-class UAR cannot be compared with a 6-class one,
since chance moves from 0.167 to 0.250.

`uar_egg_vs_preEGG.json` holds the UAR comparison between the two datasets.
