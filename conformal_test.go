package conformal

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

// The central claim of this package is empirical, so the tests are too: draw
// data, calibrate, predict, and check that realized coverage lands where it was
// promised. A fixed seed keeps it deterministic.

func gaussianData(rng *rand.Rand, n int, sd float64) (actual, predicted []float64) {
	actual = make([]float64, n)
	predicted = make([]float64, n)
	for i := range actual {
		truth := rng.Float64() * 100
		predicted[i] = truth
		actual[i] = truth + rng.NormFloat64()*sd
	}
	return
}

func TestSplitAchievesTargetCoverage(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	calA, calP := gaussianData(rng, 2000, 5)

	s := NewSplit()
	if err := s.Calibrate(calA, calP); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	for _, alpha := range []float64{0.2, 0.1, 0.05} {
		testA, testP := gaussianData(rng, 4000, 5)
		ivs := make([]Interval, len(testA))
		for i := range testA {
			iv, err := s.Interval(testP[i], alpha)
			if err != nil {
				t.Fatalf("Interval: %v", err)
			}
			ivs[i] = iv
		}
		cov, err := Evaluate(ivs, testA, alpha)
		if err != nil {
			t.Fatalf("Evaluate: %v", err)
		}
		// Coverage is a random quantity; allow finite-sample slack but require
		// it to sit near the target on both sides.
		if math.Abs(cov.Gap()) > 0.02 {
			t.Fatalf("alpha=%v: %s", alpha, cov)
		}
	}
}

func TestCoverageHoldsForAWildlyWrongModel(t *testing.T) {
	// Conformal makes no assumption about model quality. A biased, heavy-tailed
	// model should still be covered at the target — with wider intervals.
	rng := rand.New(rand.NewSource(11))
	n := 3000
	calA := make([]float64, n)
	calP := make([]float64, n)
	for i := range calA {
		truth := rng.Float64() * 10
		calP[i] = truth*0.3 + 40 // badly biased
		calA[i] = truth + rng.NormFloat64()*3
		if i%20 == 0 {
			calA[i] += 100 * rng.NormFloat64() // heavy tail
		}
	}
	s := NewSplit()
	if err := s.Calibrate(calA, calP); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	alpha := 0.1
	ivs := make([]Interval, n)
	for i := range calP {
		iv, _ := s.Interval(calP[i], alpha)
		ivs[i] = iv
	}
	cov, err := Evaluate(ivs, calA, alpha)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if cov.Rate < 0.88 {
		t.Fatalf("a bad model must still be covered: %s", cov)
	}
}

func TestQuantileUsesFiniteSampleCorrection(t *testing.T) {
	// With n=9 and alpha=0.1, ceil((9+1)*0.9) = 9: the largest score, not the
	// 90th percentile of nine points. Getting this wrong under-covers.
	s := NewSplit()
	scores := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}
	if err := s.CalibrateScores(scores); err != nil {
		t.Fatalf("CalibrateScores: %v", err)
	}
	q, err := s.Quantile(0.1)
	if err != nil {
		t.Fatalf("Quantile: %v", err)
	}
	if q != 9 {
		t.Fatalf("got %v, want 9", q)
	}
}

func TestAlphaTooSmallForCalibrationSet(t *testing.T) {
	s := NewSplit()
	if err := s.CalibrateScores([]float64{1, 2, 3}); err != nil {
		t.Fatalf("CalibrateScores: %v", err)
	}
	// 99% coverage needs at least 99 calibration points.
	if _, err := s.Quantile(0.01); !errors.Is(err, ErrTooFewSamples) {
		t.Fatalf("got %v, want ErrTooFewSamples", err)
	}
}

func TestMinCalibrationSize(t *testing.T) {
	tests := []struct {
		alpha float64
		want  int
	}{{0.1, 9}, {0.05, 19}, {0.01, 99}}
	for _, tc := range tests {
		got, err := MinCalibrationSize(tc.alpha)
		if err != nil {
			t.Fatalf("MinCalibrationSize(%v): %v", tc.alpha, err)
		}
		if got != tc.want {
			t.Fatalf("MinCalibrationSize(%v) = %d, want %d", tc.alpha, got, tc.want)
		}
		// The boundary must agree with what Quantile accepts.
		s := NewSplit()
		if err := s.CalibrateScores(make([]float64, got)); err != nil {
			t.Fatal(err)
		}
		if _, err := s.Quantile(tc.alpha); err != nil {
			t.Fatalf("n=%d should support alpha=%v: %v", got, tc.alpha, err)
		}
		s2 := NewSplit()
		if err := s2.CalibrateScores(make([]float64, got-1)); err != nil {
			t.Fatal(err)
		}
		if _, err := s2.Quantile(tc.alpha); !errors.Is(err, ErrTooFewSamples) {
			t.Fatalf("n=%d should NOT support alpha=%v, got %v", got-1, tc.alpha, err)
		}
	}
}

func TestNormalizedNarrowsEasyPoints(t *testing.T) {
	// Heteroscedastic truth: noise grows with x. A normalized predictor should
	// keep coverage while giving easy points narrower intervals than hard ones.
	rng := rand.New(rand.NewSource(3))
	n := 4000
	a := make([]float64, n)
	p := make([]float64, n)
	sig := make([]float64, n)
	for i := range a {
		x := rng.Float64() * 10
		p[i] = x
		sig[i] = 0.5 + x // known difficulty
		a[i] = x + rng.NormFloat64()*sig[i]
	}

	nm := NewNormalized()
	if err := nm.Calibrate(a, p, sig); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	alpha := 0.1
	easy, _ := nm.Interval(1, 1.5, alpha)
	hard, _ := nm.Interval(9, 9.5, alpha)
	if easy.Width() >= hard.Width() {
		t.Fatalf("easy interval %.3f should be narrower than hard %.3f", easy.Width(), hard.Width())
	}

	ivs := make([]Interval, n)
	for i := range p {
		iv, err := nm.Interval(p[i], sig[i], alpha)
		if err != nil {
			t.Fatalf("Interval: %v", err)
		}
		ivs[i] = iv
	}
	cov, err := Evaluate(ivs, a, alpha)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if math.Abs(cov.Gap()) > 0.02 {
		t.Fatalf("normalized coverage off: %s", cov)
	}
}

func TestMondrianCoversEachGroup(t *testing.T) {
	// Two groups with very different noise. Pooled calibration hits the target
	// on average while missing badly within groups; Mondrian should not.
	rng := rand.New(rand.NewSource(5))
	n := 6000
	groups := make([]string, n)
	a := make([]float64, n)
	p := make([]float64, n)
	for i := 0; i < n; i++ {
		if i%2 == 0 {
			groups[i] = "quiet"
			p[i] = 50
			a[i] = 50 + rng.NormFloat64()*1
		} else {
			groups[i] = "wild"
			p[i] = 50
			a[i] = 50 + rng.NormFloat64()*20
		}
	}

	m := NewMondrian()
	if err := m.Calibrate(groups, a, p); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	alpha := 0.1
	ivs := make([]Interval, n)
	for i := range p {
		iv, fellBack, err := m.Interval(groups[i], p[i], alpha)
		if err != nil {
			t.Fatalf("Interval: %v", err)
		}
		if fellBack {
			t.Fatalf("unexpected fallback for known group %q", groups[i])
		}
		ivs[i] = iv
	}
	byGroup, err := EvaluateByGroup(groups, ivs, a, alpha)
	if err != nil {
		t.Fatalf("EvaluateByGroup: %v", err)
	}
	for g, cov := range byGroup {
		if math.Abs(cov.Gap()) > 0.03 {
			t.Fatalf("group %s: %s", g, cov)
		}
	}
	if byGroup["quiet"].MeanWide >= byGroup["wild"].MeanWide {
		t.Fatalf("quiet group should get narrower intervals: %v vs %v",
			byGroup["quiet"].MeanWide, byGroup["wild"].MeanWide)
	}
}

func TestMondrianFallsBackForUnknownGroup(t *testing.T) {
	m := NewMondrian()
	if err := m.Calibrate([]string{"a", "a", "a"}, []float64{1, 2, 3}, []float64{1, 1, 1}); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	_, fellBack, err := m.Interval("never-seen", 0, 0.5)
	if err != nil {
		t.Fatalf("Interval: %v", err)
	}
	if !fellBack {
		t.Fatal("unknown group must report the fallback")
	}
}

func TestWeightedRepairsShiftedCoverage(t *testing.T) {
	// Calibration draws small x, test draws large x, and noise grows with x.
	// Unweighted conformal under-covers; weighted with the true ratio repairs it.
	rng := rand.New(rand.NewSource(13))
	nCal := 4000

	calA := make([]float64, nCal)
	calP := make([]float64, nCal)
	w := make([]float64, nCal)
	for i := 0; i < nCal; i++ {
		x := rng.Float64() // calibration: x ~ U(0,1)
		calP[i] = x
		calA[i] = x + rng.NormFloat64()*(0.2+x)
		// Test density is U(0,1) tilted toward large x: p_test(x) = 2x.
		w[i] = 2 * x
	}

	plain := NewSplit()
	if err := plain.Calibrate(calA, calP); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	wt := NewWeighted()
	if err := wt.Calibrate(calA, calP, w); err != nil {
		t.Fatalf("weighted Calibrate: %v", err)
	}

	// Draw the shifted test set by rejection sampling from p_test(x) = 2x.
	nTest := 6000
	testA := make([]float64, 0, nTest)
	testP := make([]float64, 0, nTest)
	for len(testA) < nTest {
		x := rng.Float64()
		if rng.Float64() > x { // accept with probability proportional to x
			continue
		}
		testP = append(testP, x)
		testA = append(testA, x+rng.NormFloat64()*(0.2+x))
	}

	alpha := 0.1
	plainIvs := make([]Interval, len(testP))
	wtIvs := make([]Interval, len(testP))
	for i, p := range testP {
		plainIvs[i], _ = plain.Interval(p, alpha)
		iv, err := wt.Interval(p, alpha)
		if err != nil {
			t.Fatalf("weighted Interval: %v", err)
		}
		wtIvs[i] = iv
	}
	plainCov, _ := Evaluate(plainIvs, testA, alpha)
	wtCov, _ := Evaluate(wtIvs, testA, alpha)

	if plainCov.Rate >= wtCov.Rate {
		t.Fatalf("weighting should improve coverage under shift: plain %s | weighted %s", plainCov, wtCov)
	}
	if wtCov.Rate < 0.87 {
		t.Fatalf("weighted coverage too low: %s", wtCov)
	}
}

func TestEffectiveNFallsWithSkew(t *testing.T) {
	w := NewWeighted()
	flat := make([]float64, 100)
	a := make([]float64, 100)
	p := make([]float64, 100)
	for i := range flat {
		flat[i] = 1
	}
	if err := w.Calibrate(a, p, flat); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	if got := w.EffectiveN(); math.Abs(got-100) > 1e-9 {
		t.Fatalf("flat weights: EffectiveN = %v, want 100", got)
	}

	skew := make([]float64, 100)
	for i := range skew {
		skew[i] = 1e-6
	}
	skew[0] = 1000
	w2 := NewWeighted()
	if err := w2.Calibrate(a, p, skew); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}
	if got := w2.EffectiveN(); got > 2 {
		t.Fatalf("one dominant weight should collapse EffectiveN, got %v", got)
	}
}

func TestInputValidation(t *testing.T) {
	s := NewSplit()
	if _, err := s.Quantile(0.1); !errors.Is(err, ErrNoCalibration) {
		t.Fatalf("got %v, want ErrNoCalibration", err)
	}
	if err := s.Calibrate([]float64{1, 2}, []float64{1}); !errors.Is(err, ErrLength) {
		t.Fatalf("got %v, want ErrLength", err)
	}
	if err := s.CalibrateScores([]float64{1}); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []float64{0, 1, -0.5, 1.5} {
		if _, err := s.Quantile(bad); !errors.Is(err, ErrAlpha) {
			t.Fatalf("alpha=%v: got %v, want ErrAlpha", bad, err)
		}
	}
	n := NewNormalized()
	if err := n.Calibrate([]float64{1}, []float64{1}, []float64{0}); err == nil {
		t.Fatal("sigma=0 must be rejected")
	}
	wt := NewWeighted()
	if err := wt.Calibrate([]float64{1}, []float64{1}, []float64{-1}); err == nil {
		t.Fatal("negative weight must be rejected")
	}
}
