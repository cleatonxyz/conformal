package quantile

import (
	"errors"
	"math"
	"testing"
)

func TestRankUsesFiniteSampleCorrection(t *testing.T) {
	tests := []struct {
		n     int
		alpha float64
		want  int
	}{
		{9, 0.1, 9},    // ceil(10*0.9) = 9, the largest score
		{19, 0.1, 18},  // ceil(20*0.9) = 18
		{99, 0.01, 99}, // exactly at the boundary
		{100, 0.5, 51}, // ceil(101*0.5) = 51, not 50
	}
	for _, tc := range tests {
		got, err := Rank(tc.n, tc.alpha)
		if err != nil {
			t.Fatalf("Rank(%d,%v): %v", tc.n, tc.alpha, err)
		}
		if got != tc.want {
			t.Fatalf("Rank(%d,%v) = %d, want %d", tc.n, tc.alpha, got, tc.want)
		}
	}
}

func TestRankRefusesImpossibleLevels(t *testing.T) {
	// 99% coverage is unreachable with 98 points: no order statistic can
	// promise it, and returning the max would be a lie.
	if _, err := Rank(98, 0.01); !errors.Is(err, ErrTooFew) {
		t.Fatalf("got %v, want ErrTooFew", err)
	}
	if _, err := Rank(0, 0.1); !errors.Is(err, ErrTooFew) {
		t.Fatalf("n=0: got %v, want ErrTooFew", err)
	}
}

func TestMinSizeAgreesWithRank(t *testing.T) {
	for _, alpha := range []float64{0.5, 0.2, 0.1, 0.05, 0.01, 0.001} {
		n := MinSize(alpha)
		if _, err := Rank(n, alpha); err != nil {
			t.Fatalf("MinSize(%v)=%d should be usable: %v", alpha, n, err)
		}
		if _, err := Rank(n-1, alpha); !errors.Is(err, ErrTooFew) {
			t.Fatalf("MinSize(%v)=%d should be minimal, but %d worked", alpha, n, n-1)
		}
	}
}

func TestConformal(t *testing.T) {
	sorted := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}
	got, err := Conformal(sorted, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if got != 9 {
		t.Fatalf("got %v, want 9", got)
	}
}

func TestWeightedMatchesUnweightedWhenFlat(t *testing.T) {
	// Equal weights must reproduce the unweighted quantile, or the weighted
	// path is silently doing something else.
	scores := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	weights := make([]float64, len(scores))
	for i := range weights {
		weights[i] = 1
	}
	for _, alpha := range []float64{0.5, 0.2, 0.1} {
		plain, err := Conformal(scores, alpha)
		if err != nil {
			t.Fatal(err)
		}
		w, err := Weighted(scores, weights, alpha)
		if err != nil {
			t.Fatal(err)
		}
		if plain != w {
			t.Fatalf("alpha=%v: weighted %v != unweighted %v", alpha, w, plain)
		}
	}
}

func TestWeightedShiftsWithMass(t *testing.T) {
	// Putting all the weight on the small scores must pull the quantile down.
	scores := []float64{1, 2, 3, 100, 200}
	low := []float64{10, 10, 10, 0.001, 0.001}
	high := []float64{0.001, 0.001, 0.001, 10, 10}

	lq, err := Weighted(scores, low, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	hq, err := Weighted(scores, high, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	if lq >= hq {
		t.Fatalf("weight on small scores should give a smaller quantile: %v vs %v", lq, hq)
	}
}

func TestEffectiveN(t *testing.T) {
	flat := []float64{1, 1, 1, 1}
	if got := EffectiveN(flat); math.Abs(got-4) > 1e-9 {
		t.Fatalf("flat: got %v, want 4", got)
	}
	skew := []float64{1000, 1e-9, 1e-9, 1e-9}
	if got := EffectiveN(skew); got > 1.01 {
		t.Fatalf("one dominant weight should collapse to ~1, got %v", got)
	}
	if got := EffectiveN(nil); got != 0 {
		t.Fatalf("empty: got %v, want 0", got)
	}
}

func TestSortedCopyDoesNotMutate(t *testing.T) {
	in := []float64{3, 1, 2}
	out := SortedCopy(in)
	if in[0] != 3 {
		t.Fatal("input was mutated")
	}
	if out[0] != 1 || out[2] != 3 {
		t.Fatalf("not sorted: %v", out)
	}
}
