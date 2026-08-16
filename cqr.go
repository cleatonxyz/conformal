package conformal

import (
	"fmt"
	"math"

	"github.com/cleatonxyz/conformal/internal/quantile"
)

// CQR is conformalized quantile regression: intervals that are asymmetric and
// input-dependent, built on a model that already predicts quantiles.
//
// Split conformal adds the same width above and below every prediction. That is
// wrong whenever the truth is skewed — a survival horizon can overrun by a lot
// and undershoot only to zero, and a symmetric interval spends width where
// nothing lives. CQR instead calibrates the model's own lower and upper
// quantile predictions, so the interval keeps their shape and only corrects
// their level.
//
// Feed it predictions from a quantile regressor fitted at alpha/2 and
// 1-alpha/2. If those quantiles are already well calibrated the correction is
// near zero; if they are over-confident it widens them by exactly enough.
type CQR struct {
	scores []float64 // sorted conformity scores
}

// NewCQR returns an empty predictor.
func NewCQR() *CQR { return &CQR{} }

// Calibrate records the conformity score for each held-out point:
//
//	max(lo - y, y - hi)
//
// It is negative when the point falls comfortably inside the predicted band and
// positive when it falls outside, so one score captures both directions of
// error without deciding in advance which one matters.
func (c *CQR) Calibrate(actual, lo, hi []float64) error {
	if len(actual) != len(lo) || len(actual) != len(hi) {
		return fmt.Errorf("%w: actual=%d lo=%d hi=%d", ErrLength, len(actual), len(lo), len(hi))
	}
	if len(actual) == 0 {
		return ErrNoCalibration
	}
	scores := make([]float64, len(actual))
	for i := range actual {
		if lo[i] > hi[i] {
			return fmt.Errorf("conformal: lo %v above hi %v at index %d", lo[i], hi[i], i)
		}
		if math.IsNaN(actual[i]) || math.IsNaN(lo[i]) || math.IsNaN(hi[i]) {
			return fmt.Errorf("conformal: NaN at index %d", i)
		}
		scores[i] = math.Max(lo[i]-actual[i], actual[i]-hi[i])
	}
	c.scores = quantile.SortedCopy(scores)
	return nil
}

// Interval corrects a predicted quantile band to the requested level.
//
// The correction can be negative, which tightens an over-wide band. That is not
// a bug to guard against: if the underlying quantile model is conservative,
// conformal should hand back the efficiency rather than keep padding it.
func (c *CQR) Interval(lo, hi, alpha float64) (Interval, error) {
	if len(c.scores) == 0 {
		return Interval{}, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return Interval{}, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	if lo > hi {
		return Interval{}, fmt.Errorf("conformal: lo %v above hi %v", lo, hi)
	}
	q, err := quantile.Conformal(c.scores, alpha)
	if err != nil {
		return Interval{}, fmt.Errorf("%w: alpha=%v needs n>=%d, have %d",
			ErrTooFewSamples, alpha, quantile.MinSize(alpha), len(c.scores))
	}
	return Interval{Lo: lo - q, Hi: hi + q}, nil
}

// N is the size of the calibration set.
func (c *CQR) N() int { return len(c.scores) }

// Correction returns the amount added to each side at this level: positive
// means the underlying quantile model was over-confident, negative means it was
// conservative and CQR is handing width back.
func (c *CQR) Correction(alpha float64) (float64, error) {
	if len(c.scores) == 0 {
		return 0, ErrNoCalibration
	}
	q, err := quantile.Conformal(c.scores, alpha)
	if err != nil {
		return 0, fmt.Errorf("%w: alpha=%v needs n>=%d, have %d",
			ErrTooFewSamples, alpha, quantile.MinSize(alpha), len(c.scores))
	}
	return q, nil
}
