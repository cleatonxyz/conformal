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

Plus `Evaluate` / `EvaluateByGroup` for realized coverage, and
`MinCalibrationSize` for the check to run *before* collecting data.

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

- CV+ and jackknife+ (use all data instead of holding a split out)
- conformalized quantile regression (asymmetric intervals)
- classification: adaptive prediction sets

## License

MIT
