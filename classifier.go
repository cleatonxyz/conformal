package conformal

import (
	"fmt"
	"sort"

	"github.com/cleatonxyz/conformal/internal/quantile"
)

// Classifier produces prediction *sets* rather than a single label.
//
// A classifier that returns one label with 92% confidence tells you nothing
// about what else was plausible. A conformal prediction set contains the true
// label at the rate you asked for, and its size is the honest signal: one label
// means the model is sure, four labels means it is guessing and the decision
// downstream should reflect that.
//
// Two score functions, with a real trade-off:
//
//   - LAC (least ambiguous set-valued classifier), the default: smallest
//     average sets, but it under-covers hard inputs and over-covers easy ones.
//   - APS (adaptive prediction sets): larger sets, but coverage that holds much
//     more evenly across the difficulty range.
//
// Pick LAC when total set size is the cost; pick APS when being wrong on hard
// cases is the cost.
type Classifier struct {
	scores   []float64
	adaptive bool
}

// NewClassifier returns a LAC predictor.
func NewClassifier() *Classifier { return &Classifier{} }

// NewAdaptiveClassifier returns an APS predictor.
func NewAdaptiveClassifier() *Classifier { return &Classifier{adaptive: true} }

// Calibrate records scores from held-out data.
//
// probs[i] holds the model's class probabilities for point i, and labels[i] is
// the index of the true class. Probabilities need not sum to exactly 1; only
// their ordering and relative size are used.
func (c *Classifier) Calibrate(probs [][]float64, labels []int) error {
	if len(probs) != len(labels) {
		return fmt.Errorf("%w: probs=%d labels=%d", ErrLength, len(probs), len(labels))
	}
	if len(probs) == 0 {
		return ErrNoCalibration
	}
	scores := make([]float64, len(probs))
	for i, p := range probs {
		if labels[i] < 0 || labels[i] >= len(p) {
			return fmt.Errorf("conformal: label %d out of range for %d classes at index %d",
				labels[i], len(p), i)
		}
		if c.adaptive {
			scores[i] = apsScore(p, labels[i])
		} else {
			scores[i] = 1 - p[labels[i]]
		}
	}
	c.scores = quantile.SortedCopy(scores)
	return nil
}

// apsScore is the total probability mass ranked at or above the true class:
// how deep into the sorted list you must go before the truth is included.
func apsScore(p []float64, label int) float64 {
	idx := make([]int, len(p))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return p[idx[a]] > p[idx[b]] })

	cum := 0.0
	for _, j := range idx {
		cum += p[j]
		if j == label {
			break
		}
	}
	return cum
}

// PredictionSet returns the class indices to include at level alpha, sorted by
// descending probability.
func (c *Classifier) PredictionSet(probs []float64, alpha float64) ([]int, error) {
	if len(c.scores) == 0 {
		return nil, ErrNoCalibration
	}
	if alpha <= 0 || alpha >= 1 {
		return nil, fmt.Errorf("%w: got %v", ErrAlpha, alpha)
	}
	// APS thresholds cumulative mass from the top, so the quantile it needs is
	// the (1-alpha) one; LAC thresholds 1-p, which is the same rank on the
	// scores it stored.
	q, err := quantile.Conformal(c.scores, alpha)
	if err != nil {
		return nil, fmt.Errorf("%w: alpha=%v needs n>=%d, have %d",
			ErrTooFewSamples, alpha, quantile.MinSize(alpha), len(c.scores))
	}

	order := make([]int, len(probs))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })

	var out []int
	if c.adaptive {
		cum := 0.0
		for _, j := range order {
			out = append(out, j)
			cum += probs[j]
			if cum >= q {
				break
			}
		}
		return out, nil
	}
	for _, j := range order {
		if 1-probs[j] <= q {
			out = append(out, j)
		}
	}
	if len(out) == 0 {
		// An empty set is technically allowed by LAC but useless to act on, so
		// return the single most likely class and let coverage take the hit
		// rather than handing back nothing.
		out = append(out, order[0])
	}
	return out, nil
}

// N is the size of the calibration set.
func (c *Classifier) N() int { return len(c.scores) }

// SetCoverage summarizes realized coverage and set size.
type SetCoverage struct {
	N       int
	Covered int
	Rate    float64
	Target  float64
	// MeanSize is the average number of labels per set: the price paid for the
	// coverage, and the number to compare between methods.
	MeanSize float64
	// Singletons is the share of inputs the model resolved to one label.
	Singletons float64
}

// Gap is observed coverage minus target.
func (s SetCoverage) Gap() float64 { return s.Rate - s.Target }

func (s SetCoverage) String() string {
	return fmt.Sprintf("coverage %.3f (target %.3f, gap %+.3f) over n=%d, mean set %.2f, singletons %.1f%%",
		s.Rate, s.Target, s.Gap(), s.N, s.MeanSize, 100*s.Singletons)
}

// EvaluateSets measures realized coverage of prediction sets.
func EvaluateSets(sets [][]int, labels []int, alpha float64) (SetCoverage, error) {
	if len(sets) != len(labels) {
		return SetCoverage{}, fmt.Errorf("%w: sets=%d labels=%d", ErrLength, len(sets), len(labels))
	}
	if len(sets) == 0 {
		return SetCoverage{}, ErrNoCalibration
	}
	covered, totalSize, singles := 0, 0, 0
	for i, s := range sets {
		totalSize += len(s)
		if len(s) == 1 {
			singles++
		}
		for _, c := range s {
			if c == labels[i] {
				covered++
				break
			}
		}
	}
	n := float64(len(sets))
	return SetCoverage{
		N:          len(sets),
		Covered:    covered,
		Rate:       float64(covered) / n,
		Target:     1 - alpha,
		MeanSize:   float64(totalSize) / n,
		Singletons: float64(singles) / n,
	}, nil
}
