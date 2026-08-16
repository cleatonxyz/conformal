// Package conformal turns model predictions into intervals with a coverage
// guarantee, using split conformal prediction.
//
// The guarantee is distribution-free and finite-sample: given exchangeable
// calibration and test data, an interval built at level alpha contains the true
// value with probability at least 1-alpha, whatever the underlying model is.
// Nothing here inspects or trusts the model — it only sees residuals.
//
// This is not a confidence score from the model. A model's own probability is
// whatever training happened to produce; a conformal interval is a statement
// about the frequency with which the interval is right.
package conformal

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

var (
	// ErrNoCalibration means Calibrate was never called, or was called with no data.
	ErrNoCalibration = errors.New("conformal: no calibration data")
	// ErrAlpha means alpha is outside (0, 1).
	ErrAlpha = errors.New("conformal: alpha must be in (0,1)")
	// ErrTooFewSamples means the calibration set cannot support the requested
	// level: with n points the smallest achievable alpha is 1/(n+1).
	ErrTooFewSamples = errors.New("conformal: calibration set too small for this alpha")
	// ErrLength means paired slices had different lengths.
	ErrLength = errors.New("conformal: mismatched slice lengths")
)

// Interval is a prediction interval. Both bounds are inclusive.
type Interval struct {
	Lo, Hi float64
}

// Contains reports whether y falls inside the interval.
func (i Interval) Contains(y float64) bool { return y >= i.Lo && y <= i.Hi }

// Width is Hi-Lo. Narrower is better at equal coverage, and comparing widths is
// the only fair way to rank two methods that both hit their target.
func (i Interval) Width() float64 { return i.Hi - i.Lo }

// Split is a split conformal predictor for regression.
//
// The zero value is not usable; construct one with NewSplit and feed it a
// calibration set that the model never saw during training. Reusing training
// data breaks the guarantee — the residuals are optimistic, and the intervals
// come out too narrow.
type Split struct {
	scores []float64 // sorted nonconformity scores
}

// NewSplit returns an empty predictor.
func NewSplit() *Split { return &Split{} }

// Calibrate records the nonconformity scores |y - yhat| from a held-out set.
// Calling it again replaces the previous calibration.
func (s *Split) Calibrate(actual, predicted []float64) error {
	if len(actual) != len(predicted) {
		return fmt.Errorf("%w: %d actual vs %d predicted", ErrLength, len(actual), len(predicted))
	}
	if len(actual) == 0 {
		return ErrNoCalibration
	}
	scores := make([]float64, len(actual))
	for i := range actual {
		if math.IsNaN(actual[i]) || math.IsNaN(predicted[i]) {
			return fmt.Errorf("conformal: NaN at index %d", i)
		}
		scores[i] = math.Abs(actual[i] - predicted[i])
	}
	sort.Float64s(scores)
	s.scores = scores
	return nil
}

// CalibrateScores records precomputed nonconformity scores directly, for score
// functions other than the absolute residual.
func (s *Split) CalibrateScores(scores []float64) error {
	if len(scores) == 0 {
		return ErrNoCalibration
	}
	cp := append([]float64(nil), scores...)
	sort.Float64s(cp)
	s.scores = cp
	return nil
}

// N is the size of the calibration set.
func (s *Split) N() int { return len(s.scores) }

// Quantile returns the conformal quantile at level alpha: the (1-alpha)
// quantile of calibration scores with the finite-sample correction.
//
// The correction is the ceil((n+1)(1-alpha))-th smallest score, not the plain
// empirical quantile. Without it the guarantee is only asymptotic, and at the
// small calibration sets that show up in practice the difference is the
// difference between hitting 90% and quietly getting 87%.
func (s *Split) Quantile(alpha float64) (float64, error) {
	if len(s.scores) == 0 {
		return 0, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return 0, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	n := float64(len(s.scores))
	k := int(math.Ceil((n + 1) * (1 - alpha)))
	if k > len(s.scores) {
		// Asking for coverage the calibration set cannot support. Saying so is
		// better than silently returning the max score and implying it holds.
		return 0, fmt.Errorf("%w: alpha=%v needs n>=%d, have %d",
			ErrTooFewSamples, alpha, int(math.Ceil(1/alpha))-1, len(s.scores))
	}
	return s.scores[k-1], nil
}

// Interval returns the prediction interval around a point prediction.
func (s *Split) Interval(predicted, alpha float64) (Interval, error) {
	q, err := s.Quantile(alpha)
	if err != nil {
		return Interval{}, err
	}
	return Interval{Lo: predicted - q, Hi: predicted + q}, nil
}

// Normalized is split conformal with per-point difficulty estimates, which
// yields intervals whose width varies by input instead of one width for all.
//
// The score is |y - yhat| / sigma, where sigma is any positive estimate of how
// hard the point is (a second model fitted on residuals, a variance estimate,
// or a hand-rolled heuristic). Marginal coverage is preserved for any sigma;
// a bad sigma costs efficiency, not validity.
type Normalized struct {
	split Split
}

// NewNormalized returns an empty normalized predictor.
func NewNormalized() *Normalized { return &Normalized{} }

// Calibrate records scores |y - yhat| / sigma.
func (n *Normalized) Calibrate(actual, predicted, sigma []float64) error {
	if len(actual) != len(predicted) || len(actual) != len(sigma) {
		return fmt.Errorf("%w: actual=%d predicted=%d sigma=%d", ErrLength, len(actual), len(predicted), len(sigma))
	}
	if len(actual) == 0 {
		return ErrNoCalibration
	}
	scores := make([]float64, len(actual))
	for i := range actual {
		if sigma[i] <= 0 {
			return fmt.Errorf("conformal: sigma must be positive, got %v at index %d", sigma[i], i)
		}
		scores[i] = math.Abs(actual[i]-predicted[i]) / sigma[i]
	}
	return n.split.CalibrateScores(scores)
}

// Interval returns an interval whose width scales with sigma.
func (n *Normalized) Interval(predicted, sigma, alpha float64) (Interval, error) {
	if sigma <= 0 {
		return Interval{}, fmt.Errorf("conformal: sigma must be positive, got %v", sigma)
	}
	q, err := n.split.Quantile(alpha)
	if err != nil {
		return Interval{}, err
	}
	return Interval{Lo: predicted - q*sigma, Hi: predicted + q*sigma}, nil
}

// N is the size of the calibration set.
func (n *Normalized) N() int { return n.split.N() }
