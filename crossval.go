package conformal

import (
	"fmt"
	"math"
	"sort"
)

// CVPlus is cross-conformal prediction (CV+), which uses every observation for
// both fitting and calibration instead of holding a split out.
//
// Split conformal spends a chunk of data on calibration and never learns from
// it. When data is scarce that is expensive twice over: the model is weaker and
// the calibration set is small enough that low alphas become unreachable. CV+
// trains K models, each leaving one fold out, and calibrates on the
// out-of-fold residuals.
//
// The price is honest and worth stating: CV+ guarantees coverage of at least
// 1-2*alpha in the worst case, not 1-alpha. In practice it lands very close to
// 1-alpha, but the theory only promises the weaker bound. Use split conformal
// when you have data to spare and want the tight guarantee.
type CVPlus struct {
	k         int
	folds     []int
	residuals []float64
}

// NewCVPlus returns a predictor expecting k folds.
func NewCVPlus(k int) *CVPlus { return &CVPlus{k: k} }

// Calibrate records out-of-fold residuals.
//
// folds[i] is the fold observation i was held out of, and predicted[i] must
// come from the model that did *not* see it. Passing in-fold predictions is the
// one mistake that silently breaks the guarantee, and nothing here can detect
// it — the residuals simply come out too small.
func (c *CVPlus) Calibrate(folds []int, actual, predicted []float64) error {
	if len(folds) != len(actual) || len(actual) != len(predicted) {
		return fmt.Errorf("%w: folds=%d actual=%d predicted=%d", ErrLength, len(folds), len(actual), len(predicted))
	}
	if len(folds) == 0 {
		return ErrNoCalibration
	}
	if c.k <= 0 {
		return fmt.Errorf("conformal: k must be positive, got %d", c.k)
	}
	res := make([]float64, len(actual))
	for i := range actual {
		if folds[i] < 0 || folds[i] >= c.k {
			return fmt.Errorf("conformal: fold %d out of range [0,%d) at index %d", folds[i], c.k, i)
		}
		res[i] = math.Abs(actual[i] - predicted[i])
	}
	c.folds = append([]int(nil), folds...)
	c.residuals = res
	return nil
}

// Interval combines the K fold models' predictions at a new point.
//
// foldPredictions[k] is the prediction from the model trained without fold k.
// Each calibration point contributes a candidate bound using the model that did
// not see it, and the interval is the appropriate order statistic of those
// candidates — which is why this needs all K predictions rather than one.
func (c *CVPlus) Interval(foldPredictions []float64, alpha float64) (Interval, error) {
	if len(c.residuals) == 0 {
		return Interval{}, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return Interval{}, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	if len(foldPredictions) != c.k {
		return Interval{}, fmt.Errorf("%w: got %d fold predictions, want %d", ErrLength, len(foldPredictions), c.k)
	}

	n := len(c.residuals)
	lo := make([]float64, n)
	hi := make([]float64, n)
	for i := range c.residuals {
		p := foldPredictions[c.folds[i]]
		lo[i] = p - c.residuals[i]
		hi[i] = p + c.residuals[i]
	}
	sort.Float64s(lo)
	sort.Float64s(hi)

	// Lower bound: the floor(alpha*(n+1))-th smallest candidate.
	// Upper bound: the ceil((1-alpha)*(n+1))-th smallest candidate.
	loIdx := int(math.Floor(alpha * float64(n+1)))
	hiIdx := int(math.Ceil((1-alpha)*float64(n+1))) - 1
	if loIdx < 0 {
		loIdx = 0
	}
	if hiIdx >= n {
		if n < MinCalibrationSizeFor(alpha) {
			return Interval{}, fmt.Errorf("%w: alpha=%v needs n>=%d, have %d",
				ErrTooFewSamples, alpha, MinCalibrationSizeFor(alpha), n)
		}
		hiIdx = n - 1
	}
	return Interval{Lo: lo[loIdx], Hi: hi[hiIdx]}, nil
}

// N is the number of calibration points.
func (c *CVPlus) N() int { return len(c.residuals) }

// K is the number of folds.
func (c *CVPlus) K() int { return c.k }

// WorstCaseCoverage is the coverage CV+ actually guarantees at this alpha:
// 1-2*alpha, floored at zero.
//
// It is exported because the gap between what CV+ promises and what it
// delivers is exactly the kind of thing that gets forgotten between writing the
// code and publishing the number.
func WorstCaseCoverage(alpha float64) float64 {
	c := 1 - 2*alpha
	if c < 0 {
		return 0
	}
	return c
}

// MinCalibrationSizeFor is MinCalibrationSize without the error return, for
// internal use where alpha is already validated.
func MinCalibrationSizeFor(alpha float64) int {
	return int(math.Ceil(1/alpha)) - 1
}

// MakeFolds assigns n observations to k folds in a deterministic round robin.
//
// Round robin, not random: reproducibility matters more than shuffling here,
// and callers whose data has structure in its order should shuffle it
// themselves rather than rely on a hidden RNG they cannot seed.
func MakeFolds(n, k int) ([]int, error) {
	if k <= 0 {
		return nil, fmt.Errorf("conformal: k must be positive, got %d", k)
	}
	if n < k {
		return nil, fmt.Errorf("conformal: %d observations cannot fill %d folds", n, k)
	}
	folds := make([]int, n)
	for i := range folds {
		folds[i] = i % k
	}
	return folds, nil
}
