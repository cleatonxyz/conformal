package conformal

import (
	"fmt"
	"sort"

	"github.com/cleatonxyz/conformal/internal/quantile"
)

// Coverage summarizes how a set of intervals actually performed. Publishing a
// coverage target without measuring it is how calibrated confidence quietly
// becomes decoration.
type Coverage struct {
	N        int     // number of test points
	Covered  int     // how many intervals contained the truth
	Rate     float64 // Covered / N
	Target   float64 // 1 - alpha
	MeanWide float64 // mean interval width
	MedWide  float64 // median interval width
}

// Gap is observed coverage minus target. Negative means under-covering, which
// is the failure that matters: the interval promised more than it delivered.
func (c Coverage) Gap() float64 { return c.Rate - c.Target }

func (c Coverage) String() string {
	return fmt.Sprintf("coverage %.3f (target %.3f, gap %+.3f) over n=%d, mean width %.4g",
		c.Rate, c.Target, c.Gap(), c.N, c.MeanWide)
}

// Evaluate measures realized coverage of intervals against observed values.
func Evaluate(intervals []Interval, actual []float64, alpha float64) (Coverage, error) {
	if len(intervals) != len(actual) {
		return Coverage{}, fmt.Errorf("%w: intervals=%d actual=%d", ErrLength, len(intervals), len(actual))
	}
	if len(intervals) == 0 {
		return Coverage{}, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return Coverage{}, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}

	widths := make([]float64, len(intervals))
	covered, sumW := 0, 0.0
	for i, iv := range intervals {
		if iv.Contains(actual[i]) {
			covered++
		}
		widths[i] = iv.Width()
		sumW += widths[i]
	}
	sort.Float64s(widths)

	return Coverage{
		N:        len(intervals),
		Covered:  covered,
		Rate:     float64(covered) / float64(len(intervals)),
		Target:   1 - alpha,
		MeanWide: sumW / float64(len(intervals)),
		MedWide:  median(widths),
	}, nil
}

// EvaluateByGroup reports coverage per group, so an average that looks fine
// cannot hide a group that is being under-covered.
func EvaluateByGroup(groups []string, intervals []Interval, actual []float64, alpha float64) (map[string]Coverage, error) {
	if len(groups) != len(intervals) || len(groups) != len(actual) {
		return nil, fmt.Errorf("%w: groups=%d intervals=%d actual=%d", ErrLength, len(groups), len(intervals), len(actual))
	}
	idx := make(map[string][]int)
	for i, g := range groups {
		idx[g] = append(idx[g], i)
	}
	out := make(map[string]Coverage, len(idx))
	for g, ids := range idx {
		iv := make([]Interval, len(ids))
		ac := make([]float64, len(ids))
		for j, i := range ids {
			iv[j], ac[j] = intervals[i], actual[i]
		}
		c, err := Evaluate(iv, ac, alpha)
		if err != nil {
			return nil, fmt.Errorf("group %q: %w", g, err)
		}
		out[g] = c
	}
	return out, nil
}

// MinCalibrationSize returns the smallest calibration set that can support a
// given alpha, which is ceil(1/alpha) - 1.
//
// Call it before collecting data, not after: at alpha=0.01 no calibration set
// of 50 points can deliver 99% coverage, and finding that out at prediction
// time is too late.
func MinCalibrationSize(alpha float64) (int, error) {
	if alpha <= 0 || alpha >= 1 {
		return 0, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	return quantile.MinSize(alpha), nil
}

func median(sorted []float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return sorted[n/2]
	}
	return (sorted[n/2-1] + sorted[n/2]) / 2
}
