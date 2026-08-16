package conformal

import (
	"fmt"
	"math"
	"sort"
)

// Weighted is split conformal under covariate shift.
//
// Plain conformal assumes calibration and test points are exchangeable. That
// assumption fails whenever the world moved between calibration and prediction
// — a new market regime, a different chain, a distribution of inputs that
// drifted. Weighted conformal repairs it by reweighting each calibration point
// by the likelihood ratio w(x) = p_test(x) / p_calib(x) and taking a weighted
// quantile.
//
// The catch, stated plainly: the guarantee is only as good as the weights. If
// w is wrong, coverage is wrong. Estimating w is a modelling problem this
// package does not solve — commonly it comes from a discriminator trained to
// tell calibration inputs from test inputs, where w = p/(1-p).
type Weighted struct {
	scores  []float64
	weights []float64
}

// NewWeighted returns an empty weighted predictor.
func NewWeighted() *Weighted { return &Weighted{} }

// Calibrate records residual scores together with their likelihood-ratio
// weights. Weights must be positive; they need not sum to anything in
// particular, since they are normalized internally.
func (w *Weighted) Calibrate(actual, predicted, weights []float64) error {
	if len(actual) != len(predicted) || len(actual) != len(weights) {
		return fmt.Errorf("%w: actual=%d predicted=%d weights=%d", ErrLength, len(actual), len(predicted), len(weights))
	}
	if len(actual) == 0 {
		return ErrNoCalibration
	}
	type pair struct{ score, weight float64 }
	ps := make([]pair, len(actual))
	for i := range actual {
		if weights[i] <= 0 || math.IsInf(weights[i], 0) || math.IsNaN(weights[i]) {
			return fmt.Errorf("conformal: weight must be finite and positive, got %v at index %d", weights[i], i)
		}
		ps[i] = pair{math.Abs(actual[i] - predicted[i]), weights[i]}
	}
	sort.Slice(ps, func(i, j int) bool { return ps[i].score < ps[j].score })

	w.scores = make([]float64, len(ps))
	w.weights = make([]float64, len(ps))
	for i, p := range ps {
		w.scores[i], w.weights[i] = p.score, p.weight
	}
	return nil
}

// Quantile returns the weighted conformal quantile at level alpha.
//
// The test point itself enters with weight 1 after normalization — it is a
// candidate for the quantile like any calibration point, which is what keeps
// the correction finite-sample rather than asymptotic.
func (w *Weighted) Quantile(alpha float64) (float64, error) {
	if len(w.scores) == 0 {
		return 0, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return 0, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	total := 1.0 // the test point's own weight
	for _, x := range w.weights {
		total += x
	}
	target := (1 - alpha) * total

	cum := 0.0
	for i, x := range w.weights {
		cum += x
		if cum >= target {
			return w.scores[i], nil
		}
	}
	// Even all calibration mass together does not reach the target: the test
	// point's own weight would be needed, meaning this alpha is unreachable.
	return 0, fmt.Errorf("%w: alpha=%v unreachable with n=%d under these weights",
		ErrTooFewSamples, alpha, len(w.scores))
}

// Interval returns the shift-corrected prediction interval.
func (w *Weighted) Interval(predicted, alpha float64) (Interval, error) {
	q, err := w.Quantile(alpha)
	if err != nil {
		return Interval{}, err
	}
	return Interval{Lo: predicted - q, Hi: predicted + q}, nil
}

// N is the size of the calibration set.
func (w *Weighted) N() int { return len(w.scores) }

// EffectiveN is Kish's effective sample size, sum(w)^2 / sum(w^2).
//
// It answers the question the raw count hides: highly skewed weights mean a few
// points carry the quantile, and a calibration set of 1000 with an effective
// size of 12 should not be trusted at alpha=0.01.
func (w *Weighted) EffectiveN() float64 {
	if len(w.weights) == 0 {
		return 0
	}
	var sum, sumSq float64
	for _, x := range w.weights {
		sum += x
		sumSq += x * x
	}
	return sum * sum / sumSq
}
