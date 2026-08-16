// Package quantile holds the order-statistic machinery the conformal
// predictors share.
//
// It is internal because the exact index arithmetic is the part most likely to
// change, and it is not something a caller should depend on directly. Getting
// it wrong is also the single easiest way to under-cover, which is why it has
// its own tests rather than being verified only through the predictors.
package quantile

import (
	"errors"
	"math"
	"sort"
)

// ErrTooFew means the sample cannot support the requested level.
var ErrTooFew = errors.New("sample too small for this level")

// Rank returns the 1-based index of the conformal quantile for n scores at
// level alpha: ceil((n+1)(1-alpha)).
//
// The +1 is the finite-sample correction. Without it the coverage guarantee is
// asymptotic only, and on the small calibration sets that show up in practice
// the difference is the difference between hitting 90% and quietly getting 87%.
func Rank(n int, alpha float64) (int, error) {
	if n <= 0 {
		return 0, ErrTooFew
	}
	k := int(math.Ceil(float64(n+1) * (1 - alpha)))
	if k > n {
		return 0, ErrTooFew
	}
	if k < 1 {
		k = 1
	}
	return k, nil
}

// MinSize is the smallest sample that can support alpha: ceil(1/alpha) - 1.
func MinSize(alpha float64) int {
	return int(math.Ceil(1/alpha)) - 1
}

// Conformal returns the conformal quantile of already-sorted scores.
func Conformal(sorted []float64, alpha float64) (float64, error) {
	k, err := Rank(len(sorted), alpha)
	if err != nil {
		return 0, err
	}
	return sorted[k-1], nil
}

// Weighted returns the weighted conformal quantile.
//
// The test point enters with weight 1 in the normalization: it is a candidate
// for the quantile like any calibration point, which is what keeps the
// correction finite-sample rather than asymptotic.
//
// scores and weights must be sorted by score ascending.
func Weighted(scores, weights []float64, alpha float64) (float64, error) {
	if len(scores) == 0 || len(scores) != len(weights) {
		return 0, ErrTooFew
	}
	total := 1.0
	for _, w := range weights {
		total += w
	}
	target := (1 - alpha) * total

	cum := 0.0
	for i, w := range weights {
		cum += w
		if cum >= target {
			return scores[i], nil
		}
	}
	return 0, ErrTooFew
}

// SortedCopy returns a sorted copy, leaving the caller's slice alone.
func SortedCopy(xs []float64) []float64 {
	out := append([]float64(nil), xs...)
	sort.Float64s(out)
	return out
}

// EffectiveN is Kish's effective sample size, sum(w)^2 / sum(w^2).
//
// It answers the question a raw count hides: with skewed weights a handful of
// points carry the quantile, and a set of 1000 with an effective size of 12
// should not be trusted at alpha=0.01.
func EffectiveN(weights []float64) float64 {
	if len(weights) == 0 {
		return 0
	}
	var sum, sumSq float64
	for _, w := range weights {
		sum += w
		sumSq += w * w
	}
	if sumSq == 0 {
		return 0
	}
	return sum * sum / sumSq
}
