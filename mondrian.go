package conformal

import (
	"fmt"
	"sort"
)

// Mondrian calibrates one predictor per group, giving coverage within each
// group rather than only on average across all of them.
//
// Marginal coverage can hide a real problem: a predictor can hit 90% overall
// while covering 98% of easy cases and 60% of hard ones. If the groups differ
// in a way that matters — chain, venue, size bucket — the average is the wrong
// thing to guarantee.
type Mondrian struct {
	groups map[string]*Split
	// fallback pools every observation, used when a group is unseen or too small.
	fallback *Split
}

// NewMondrian returns an empty group-conditional predictor.
func NewMondrian() *Mondrian {
	return &Mondrian{groups: make(map[string]*Split), fallback: NewSplit()}
}

// Calibrate partitions the calibration set by group label.
func (m *Mondrian) Calibrate(groups []string, actual, predicted []float64) error {
	if len(groups) != len(actual) || len(actual) != len(predicted) {
		return fmt.Errorf("%w: groups=%d actual=%d predicted=%d", ErrLength, len(groups), len(actual), len(predicted))
	}
	if len(groups) == 0 {
		return ErrNoCalibration
	}
	byGroup := make(map[string][]int)
	for i, g := range groups {
		byGroup[g] = append(byGroup[g], i)
	}
	m.groups = make(map[string]*Split, len(byGroup))
	for g, idx := range byGroup {
		a := make([]float64, len(idx))
		p := make([]float64, len(idx))
		for j, i := range idx {
			a[j], p[j] = actual[i], predicted[i]
		}
		s := NewSplit()
		if err := s.Calibrate(a, p); err != nil {
			return fmt.Errorf("group %q: %w", g, err)
		}
		m.groups[g] = s
	}
	m.fallback = NewSplit()
	return m.fallback.Calibrate(actual, predicted)
}

// Interval returns the interval for a point in the named group.
//
// When the group is unknown or too small to support alpha, it falls back to the
// pooled calibration and reports that in the returned bool. A caller that must
// not silently accept a weaker guarantee should check it.
func (m *Mondrian) Interval(group string, predicted, alpha float64) (Interval, bool, error) {
	if s, ok := m.groups[group]; ok {
		iv, err := s.Interval(predicted, alpha)
		if err == nil {
			return iv, false, nil
		}
		// Group exists but is too small for this alpha: pooled beats refusing.
	}
	iv, err := m.fallback.Interval(predicted, alpha)
	return iv, true, err
}

// Groups returns the calibrated group labels, sorted.
func (m *Mondrian) Groups() []string {
	out := make([]string, 0, len(m.groups))
	for g := range m.groups {
		out = append(out, g)
	}
	sort.Strings(out)
	return out
}

// GroupN returns the calibration size for a group, or 0 if unseen.
func (m *Mondrian) GroupN(group string) int {
	if s, ok := m.groups[group]; ok {
		return s.N()
	}
	return 0
}
