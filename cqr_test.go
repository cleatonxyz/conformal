package conformal

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

// skewedData simulates a target whose error is asymmetric: it overshoots far
// more often than it undershoots, which is exactly where a symmetric interval
// wastes width.
func skewedData(rng *rand.Rand, n int) (actual, lo, hi, mid []float64) {
	for i := 0; i < n; i++ {
		base := 10 + rng.Float64()*5
		// Right-skewed noise: small negative, occasionally large positive.
		noise := -0.5 + rng.ExpFloat64()*2
		actual = append(actual, base+noise)
		// A quantile model that knows the shape but is slightly over-confident.
		lo = append(lo, base-0.4)
		hi = append(hi, base+3.5)
		mid = append(mid, base)
	}
	return
}

func TestCQRHitsTargetCoverage(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	calA, calLo, calHi, _ := skewedData(rng, 2000)

	c := NewCQR()
	if err := c.Calibrate(calA, calLo, calHi); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	const alpha = 0.1
	testA, testLo, testHi, _ := skewedData(rng, 4000)
	ivs := make([]Interval, len(testA))
	for i := range testA {
		iv, err := c.Interval(testLo[i], testHi[i], alpha)
		if err != nil {
			t.Fatalf("Interval: %v", err)
		}
		ivs[i] = iv
	}
	cov, err := Evaluate(ivs, testA, alpha)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(cov.Gap()) > 0.02 {
		t.Fatalf("CQR coverage off: %s", cov)
	}
}

func TestCQRBeatsSymmetricOnSkewedData(t *testing.T) {
	// The reason CQR exists. Both must cover; CQR should do it on less width by
	// keeping the asymmetry instead of padding both sides equally.
	rng := rand.New(rand.NewSource(103))
	calA, calLo, calHi, calMid := skewedData(rng, 3000)

	cqr := NewCQR()
	if err := cqr.Calibrate(calA, calLo, calHi); err != nil {
		t.Fatal(err)
	}
	split := NewSplit()
	if err := split.Calibrate(calA, calMid); err != nil {
		t.Fatal(err)
	}

	const alpha = 0.1
	testA, testLo, testHi, testMid := skewedData(rng, 4000)
	cqrIv := make([]Interval, len(testA))
	splitIv := make([]Interval, len(testA))
	for i := range testA {
		var err error
		if cqrIv[i], err = cqr.Interval(testLo[i], testHi[i], alpha); err != nil {
			t.Fatal(err)
		}
		if splitIv[i], err = split.Interval(testMid[i], alpha); err != nil {
			t.Fatal(err)
		}
	}
	cqrCov, _ := Evaluate(cqrIv, testA, alpha)
	splitCov, _ := Evaluate(splitIv, testA, alpha)

	if math.Abs(cqrCov.Gap()) > 0.02 || math.Abs(splitCov.Gap()) > 0.02 {
		t.Fatalf("both must cover — cqr %s | split %s", cqrCov, splitCov)
	}
	if cqrCov.MeanWide >= splitCov.MeanWide {
		t.Fatalf("CQR should be narrower on skewed data: %.3f vs %.3f",
			cqrCov.MeanWide, splitCov.MeanWide)
	}
}

func TestCQRTightensAnOverWideModel(t *testing.T) {
	// A conservative quantile model should get width handed back, not padded
	// further. The correction is negative and that is correct.
	rng := rand.New(rand.NewSource(107))
	n := 2000
	a := make([]float64, n)
	lo := make([]float64, n)
	hi := make([]float64, n)
	for i := range a {
		base := rng.Float64() * 10
		a[i] = base + rng.NormFloat64()*0.1
		lo[i] = base - 50 // absurdly wide
		hi[i] = base + 50
	}
	c := NewCQR()
	if err := c.Calibrate(a, lo, hi); err != nil {
		t.Fatal(err)
	}
	corr, err := c.Correction(0.1)
	if err != nil {
		t.Fatal(err)
	}
	if corr >= 0 {
		t.Fatalf("correction should be negative for an over-wide model, got %v", corr)
	}
	iv, err := c.Interval(0, 100, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if iv.Width() >= 100 {
		t.Fatalf("interval should have tightened, width %v", iv.Width())
	}
}

func TestCQRValidation(t *testing.T) {
	c := NewCQR()
	if _, err := c.Interval(0, 1, 0.1); !errors.Is(err, ErrNoCalibration) {
		t.Fatalf("got %v, want ErrNoCalibration", err)
	}
	if err := c.Calibrate([]float64{1}, []float64{1, 2}, []float64{3}); !errors.Is(err, ErrLength) {
		t.Fatalf("got %v, want ErrLength", err)
	}
	if err := c.Calibrate([]float64{1}, []float64{5}, []float64{2}); err == nil {
		t.Fatal("lo above hi must be rejected")
	}
	if err := c.Calibrate([]float64{1, 2, 3}, []float64{0, 1, 2}, []float64{2, 3, 4}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.Interval(0, 1, 0.001); !errors.Is(err, ErrTooFewSamples) {
		t.Fatalf("got %v, want ErrTooFewSamples", err)
	}
	if _, err := c.Interval(5, 1, 0.1); err == nil {
		t.Fatal("lo above hi at prediction must be rejected")
	}
	if c.N() != 3 {
		t.Fatalf("N = %d, want 3", c.N())
	}
}
