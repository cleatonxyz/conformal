package conformal

import (
	"errors"
	"math"
	"math/rand"
	"testing"
)

// classData draws a 4-class problem where difficulty varies: easy points get a
// confident, correct distribution, hard ones get a nearly flat one.
func classData(rng *rand.Rand, n int) (probs [][]float64, labels []int, hard []bool) {
	for i := 0; i < n; i++ {
		label := rng.Intn(4)
		p := make([]float64, 4)
		isHard := i%3 == 0
		if isHard {
			for j := range p {
				p[j] = 0.2 + rng.Float64()*0.1
			}
			// Truth only slightly favoured, so the model is often wrong.
			p[label] += 0.1
		} else {
			for j := range p {
				p[j] = rng.Float64() * 0.05
			}
			p[label] += 0.9
		}
		sum := 0.0
		for _, v := range p {
			sum += v
		}
		for j := range p {
			p[j] /= sum
		}
		// The observed label follows the distribution, not the intended one, so
		// the model is genuinely uncertain rather than secretly always right.
		probs = append(probs, p)
		labels = append(labels, sampleFrom(rng, p))
		hard = append(hard, isHard)
	}
	return
}

func sampleFrom(rng *rand.Rand, p []float64) int {
	u, cum := rng.Float64(), 0.0
	for i, v := range p {
		cum += v
		if u <= cum {
			return i
		}
	}
	return len(p) - 1
}

func TestClassifierCoversAtTarget(t *testing.T) {
	rng := rand.New(rand.NewSource(201))
	calP, calL, _ := classData(rng, 3000)

	c := NewClassifier()
	if err := c.Calibrate(calP, calL); err != nil {
		t.Fatalf("Calibrate: %v", err)
	}

	const alpha = 0.1
	testP, testL, _ := classData(rng, 4000)
	sets := make([][]int, len(testP))
	for i, p := range testP {
		s, err := c.PredictionSet(p, alpha)
		if err != nil {
			t.Fatalf("PredictionSet: %v", err)
		}
		sets[i] = s
	}
	cov, err := EvaluateSets(sets, testL, alpha)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(cov.Gap()) > 0.03 {
		t.Fatalf("%s", cov)
	}
	if cov.MeanSize < 1 || cov.MeanSize > 4 {
		t.Fatalf("implausible mean set size: %s", cov)
	}
}

func TestAdaptiveTradesSizeForEvenCoverage(t *testing.T) {
	// The documented trade-off, checked rather than asserted: APS should build
	// larger sets than LAC and spread coverage more evenly across difficulty.
	rng := rand.New(rand.NewSource(203))
	calP, calL, _ := classData(rng, 4000)

	lac := NewClassifier()
	if err := lac.Calibrate(calP, calL); err != nil {
		t.Fatal(err)
	}
	aps := NewAdaptiveClassifier()
	if err := aps.Calibrate(calP, calL); err != nil {
		t.Fatal(err)
	}

	const alpha = 0.1
	testP, testL, hard := classData(rng, 6000)
	lacSets := make([][]int, len(testP))
	apsSets := make([][]int, len(testP))
	for i, p := range testP {
		var err error
		if lacSets[i], err = lac.PredictionSet(p, alpha); err != nil {
			t.Fatal(err)
		}
		if apsSets[i], err = aps.PredictionSet(p, alpha); err != nil {
			t.Fatal(err)
		}
	}

	lacCov, _ := EvaluateSets(lacSets, testL, alpha)
	apsCov, _ := EvaluateSets(apsSets, testL, alpha)
	if apsCov.MeanSize <= lacCov.MeanSize {
		t.Fatalf("APS should build larger sets: aps %.2f vs lac %.2f", apsCov.MeanSize, lacCov.MeanSize)
	}

	// Conditional coverage on hard inputs is where LAC is expected to suffer.
	split := func(sets [][]int, want bool) ([][]int, []int) {
		var s [][]int
		var l []int
		for i := range sets {
			if hard[i] == want {
				s = append(s, sets[i])
				l = append(l, testL[i])
			}
		}
		return s, l
	}
	lacHard, lacHardL := split(lacSets, true)
	apsHard, apsHardL := split(apsSets, true)
	lacHardCov, _ := EvaluateSets(lacHard, lacHardL, alpha)
	apsHardCov, _ := EvaluateSets(apsHard, apsHardL, alpha)

	if apsHardCov.Rate <= lacHardCov.Rate {
		t.Fatalf("APS should cover hard inputs better: aps %.3f vs lac %.3f",
			apsHardCov.Rate, lacHardCov.Rate)
	}
}

func TestSetSizeSignalsConfidence(t *testing.T) {
	// The practical payoff: set size is a usable signal, not a curiosity.
	rng := rand.New(rand.NewSource(205))
	calP, calL, _ := classData(rng, 3000)
	c := NewAdaptiveClassifier()
	if err := c.Calibrate(calP, calL); err != nil {
		t.Fatal(err)
	}

	confident := []float64{0.97, 0.01, 0.01, 0.01}
	unsure := []float64{0.28, 0.26, 0.24, 0.22}

	cs, err := c.PredictionSet(confident, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	us, err := c.PredictionSet(unsure, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	if len(cs) >= len(us) {
		t.Fatalf("a confident input should yield a smaller set: %v vs %v", cs, us)
	}
	if cs[0] != 0 {
		t.Fatalf("most likely class should come first, got %v", cs)
	}
}

func TestPredictionSetNeverEmpty(t *testing.T) {
	// An empty set is technically allowed but useless to act on.
	rng := rand.New(rand.NewSource(207))
	calP, calL, _ := classData(rng, 500)
	c := NewClassifier()
	if err := c.Calibrate(calP, calL); err != nil {
		t.Fatal(err)
	}
	flat := []float64{0.25, 0.25, 0.25, 0.25}
	for _, alpha := range []float64{0.5, 0.3, 0.1, 0.02} {
		s, err := c.PredictionSet(flat, alpha)
		if err != nil {
			t.Fatal(err)
		}
		if len(s) == 0 {
			t.Fatalf("alpha=%v produced an empty set", alpha)
		}
	}
}

func TestClassifierValidation(t *testing.T) {
	c := NewClassifier()
	if _, err := c.PredictionSet([]float64{1}, 0.1); !errors.Is(err, ErrNoCalibration) {
		t.Fatalf("got %v, want ErrNoCalibration", err)
	}
	if err := c.Calibrate([][]float64{{0.5, 0.5}}, []int{0, 1}); !errors.Is(err, ErrLength) {
		t.Fatalf("got %v, want ErrLength", err)
	}
	if err := c.Calibrate([][]float64{{0.5, 0.5}}, []int{7}); err == nil {
		t.Fatal("out-of-range label must be rejected")
	}
	if err := c.Calibrate([][]float64{{0.5, 0.5}}, []int{-1}); err == nil {
		t.Fatal("negative label must be rejected")
	}
	if err := c.Calibrate([][]float64{{0.9, 0.1}, {0.2, 0.8}}, []int{0, 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := c.PredictionSet([]float64{0.5, 0.5}, 1.5); !errors.Is(err, ErrAlpha) {
		t.Fatalf("got %v, want ErrAlpha", err)
	}
	if _, err := EvaluateSets(nil, nil, 0.1); !errors.Is(err, ErrNoCalibration) {
		t.Fatalf("got %v, want ErrNoCalibration", err)
	}
}
