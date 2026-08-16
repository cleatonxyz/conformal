package conformal

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

func TestCVPlusCoversWithoutAHeldOutSplit(t *testing.T) {
	// CV+ uses every point for both fitting and calibration. Coverage should
	// land at or above the nominal level even though nothing was held out.
	rng := rand.New(rand.NewSource(301))
	const n, k = 500, 5

	folds, err := MakeFolds(n, k)
	if err != nil {
		t.Fatalf("MakeFolds: %v", err)
	}

	// Simulated fold models: each is the truth plus a small per-fold bias, so
	// out-of-fold predictions genuinely differ from in-fold ones.
	foldBias := make([]float64, k)
	for i := range foldBias {
		foldBias[i] = rng.NormFloat64() * 0.3
	}
	actual := make([]float64, n)
	oof := make([]float64, n)
	for i := 0; i < n; i++ {
		truth := rng.Float64() * 20
		actual[i] = truth + rng.NormFloat64()*2
		oof[i] = truth + foldBias[folds[i]]
	}

	cv := NewCVPlus(k)
	if err := cv.Calibrate(folds, actual, oof); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	if cv.N() != n || cv.K() != k {
		t.Fatalf("N=%d K=%d", cv.N(), cv.K())
	}

	const alpha = 0.1
	trials := 3000
	covered := 0
	for i := 0; i < trials; i++ {
		truth := rng.Float64() * 20
		y := truth + rng.NormFloat64()*2
		preds := make([]float64, k)
		for f := range preds {
			preds[f] = truth + foldBias[f]
		}
		iv, err := cv.Interval(preds, alpha)
		if err != nil {
			t.Fatalf("Interval: %v", err)
		}
		if iv.Contains(y) {
			covered++
		}
	}
	rate := float64(covered) / float64(trials)
	// CV+ guarantees only 1-2*alpha in the worst case; in practice it lands
	// near 1-alpha. Both bounds are asserted so a regression that drops it to
	// the worst case is caught.
	if rate < WorstCaseCoverage(alpha) {
		t.Fatalf("coverage %.3f below the worst-case guarantee %.3f", rate, WorstCaseCoverage(alpha))
	}
	if math.Abs(rate-(1-alpha)) > 0.03 {
		t.Fatalf("coverage %.3f is far from the nominal %.3f", rate, 1-alpha)
	}
}

func TestWorstCaseCoverage(t *testing.T) {
	tests := []struct{ alpha, want float64 }{
		{0.1, 0.8}, {0.05, 0.9}, {0.5, 0}, {0.7, 0},
	}
	for _, tc := range tests {
		if got := WorstCaseCoverage(tc.alpha); math.Abs(got-tc.want) > 1e-9 {
			t.Fatalf("WorstCaseCoverage(%v) = %v, want %v", tc.alpha, got, tc.want)
		}
	}
}

func TestMakeFolds(t *testing.T) {
	folds, err := MakeFolds(10, 3)
	if err != nil {
		t.Fatal(err)
	}
	counts := map[int]int{}
	for _, f := range folds {
		counts[f]++
	}
	if len(counts) != 3 {
		t.Fatalf("got %d distinct folds, want 3", len(counts))
	}
	// Round robin: sizes differ by at most one.
	min, max := 1<<30, 0
	for _, c := range counts {
		if c < min {
			min = c
		}
		if c > max {
			max = c
		}
	}
	if max-min > 1 {
		t.Fatalf("folds unbalanced: %v", counts)
	}
	// Deterministic across calls, so a run can be reproduced.
	again, _ := MakeFolds(10, 3)
	for i := range folds {
		if folds[i] != again[i] {
			t.Fatal("MakeFolds is not deterministic")
		}
	}
	if _, err := MakeFolds(2, 5); err == nil {
		t.Fatal("fewer observations than folds must be rejected")
	}
	if _, err := MakeFolds(10, 0); err == nil {
		t.Fatal("k=0 must be rejected")
	}
}

func TestCVPlusValidation(t *testing.T) {
	cv := NewCVPlus(3)
	if _, err := cv.Interval([]float64{1, 2, 3}, 0.1); !errors.Is(err, ErrNoCalibration) {
		t.Fatalf("got %v, want ErrNoCalibration", err)
	}
	if err := cv.Calibrate([]int{0}, []float64{1, 2}, []float64{1}); !errors.Is(err, ErrLength) {
		t.Fatalf("got %v, want ErrLength", err)
	}
	if err := cv.Calibrate([]int{9}, []float64{1}, []float64{1}); err == nil {
		t.Fatal("out-of-range fold must be rejected")
	}
	if err := cv.Calibrate([]int{0, 1, 2}, []float64{1, 2, 3}, []float64{1, 1, 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := cv.Interval([]float64{1, 2}, 0.1); !errors.Is(err, ErrLength) {
		t.Fatalf("wrong number of fold predictions: got %v, want ErrLength", err)
	}
	if _, err := cv.Interval([]float64{1, 2, 3}, 1.5); !errors.Is(err, ErrAlpha) {
		t.Fatalf("got %v, want ErrAlpha", err)
	}
	if _, err := cv.Interval([]float64{1, 2, 3}, 0.001); !errors.Is(err, ErrTooFewSamples) {
		t.Fatalf("got %v, want ErrTooFewSamples", err)
	}
	if err := NewCVPlus(0).Calibrate([]int{0}, []float64{1}, []float64{1}); err == nil {
		t.Fatal("k=0 must be rejected")
	}
}
