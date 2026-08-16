# conformal

Distribution-free prediction intervals for Go, with no dependencies.

Give it a held-out calibration set and it turns any model's point predictions
into intervals that contain the truth at a rate you choose. The guarantee is
finite-sample and makes no assumption about the model — a badly biased model
gets valid intervals, just wide ones.

> **Status: v0.** The API can still change.

## Why not the model's own confidence

A model's probability output is whatever training produced. It answers "how
sure does this network feel", which is not a frequency claim and is routinely
miscalibrated. A conformal interval answers a different question: across many
predictions, how often does this interval contain the truth. That is the number
you can put in front of someone who has to act on it.

## Install

```bash
go get github.com/cleatonxyz/conformal
```

## Use

```go
c := conformal.NewSplit()
if err := c.Calibrate(actualHeldOut, predictedHeldOut); err != nil {
    return err
}

iv, err := c.Interval(prediction, 0.10) // target 90% coverage
fmt.Println(iv.Lo, iv.Hi, iv.Width())
```

Then check what you actually got:

```go
cov, _ := conformal.Evaluate(intervals, actual, 0.10)
fmt.Println(cov) // coverage 0.902 (target 0.900, gap +0.002) over n=4000, ...
```

Runnable version: `go run ./examples/coverage`.

## What is in here

| Type | Use it when |
|---|---|
| `Split` | The default. One interval width for every point. |
| `Normalized` | You have a per-point difficulty estimate and want narrow intervals on easy points. |
| `Mondrian` | Coverage must hold *within* groups (chain, venue, size bucket), not just on average. |
| `Weighted` | Calibration and test data are not exchangeable — the world moved. |
| `CQR` | Your model already predicts quantiles, and the error is skewed. |
| `CVPlus` | Data is scarce and you cannot afford to hold a calibration split out. |
| `Classifier` | Classification: prediction *sets* instead of one label. |

Plus `Evaluate` / `EvaluateByGroup` for realized coverage, and
`MinCalibrationSize` for the check to run *before* collecting data.

## Conformalized quantile regression

Split conformal adds the same width above and below every prediction. That is
wrong whenever the truth is skewed — a horizon can overrun by a lot and
undershoot only to zero, so a symmetric interval spends width where nothing
lives. `CQR` calibrates a quantile model's own lower and upper predictions,
keeping their shape and correcting only their level.

```go
c := conformal.NewCQR()
c.Calibrate(actual, loPredicted, hiPredicted)   // from a model fitted at alpha/2 and 1-alpha/2
iv, err := c.Interval(lo, hi, 0.10)
```

The correction can come back negative, which *tightens* an over-wide band. That
is not a bug to guard against: if the quantile model is conservative, conformal
should hand the efficiency back rather than keep padding.

## Cross-conformal (CV+)

When data is scarce, holding a calibration split out costs twice — a weaker
model and a calibration set too small for low alphas. `CVPlus` trains K models,
each leaving one fold out, and calibrates on out-of-fold residuals.

```go
folds, _ := conformal.MakeFolds(n, 5)
cv := conformal.NewCVPlus(5)
cv.Calibrate(folds, actual, outOfFoldPredictions)
iv, err := cv.Interval(perFoldPredictions, 0.10)   // one prediction per fold model
```

**The price, stated plainly:** CV+ guarantees at least `1-2*alpha` in the worst
case, not `1-alpha`. In practice it lands very close to nominal —
`WorstCaseCoverage(alpha)` exists so the gap between promise and practice does
not get forgotten between writing the code and publishing the number.

## Classification: sets, not labels

A classifier returning one label at 92% confidence tells you nothing about what
else was plausible. A prediction set contains the truth at the rate you asked
for, and its size is the honest signal: one label means sure, four means
guessing.

```go
c := conformal.NewAdaptiveClassifier()      // or NewClassifier() for LAC
c.Calibrate(probs, labels)
set, err := c.PredictionSet(p, 0.10)        // []int, most likely first

cov, _ := conformal.EvaluateSets(sets, labels, 0.10)
// coverage 0.903 (target 0.900), mean set 1.84, singletons 62.1%
```

| Score | Sets | Coverage across difficulty |
|---|---|---|
| LAC (`NewClassifier`) | smallest | uneven — under-covers hard inputs |
| APS (`NewAdaptiveClassifier`) | larger | much more even |

Pick LAC when total set size is the cost; APS when being wrong on hard cases is
the cost. The test suite checks this trade-off rather than just asserting it.

## Four things that are easy to get wrong

**The calibration set must be data the model never trained on.** Reusing
training data makes the residuals optimistic and the intervals too narrow. The
package cannot detect this for you.

**Small calibration sets cannot support small alpha.** With `n` points the
smallest reachable alpha is `1/(n+1)`. Asking for 99% coverage from 50
calibration points returns `ErrTooFewSamples` instead of a number that would be
a lie. `MinCalibrationSize(0.01)` says 99 up front.

**Average coverage hides group failures.** A predictor can sit at 90% overall
while covering 98% of easy cases and 60% of hard ones. `EvaluateByGroup` shows
it; `Mondrian` fixes it.

**Weighted conformal is only as good as its weights.** Under covariate shift
the weights `w(x) = p_test(x)/p_calib(x)` have to come from somewhere — commonly
a discriminator trained to separate calibration from test inputs, where
`w = p/(1-p)`. Estimating them is a modelling problem this package does not
solve. `EffectiveN()` tells you when a few points have taken over the quantile.

## Roadmap

- jackknife+ (leave-one-out, the K=n limit of CV+)
- Mondrian variants of CQR and the classifier
- conditional coverage diagnostics beyond group-wise

## License

MIT
