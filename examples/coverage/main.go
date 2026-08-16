// Command coverage shows what conformal buys you: a model with unknown,
// non-constant error is turned into intervals that hit a chosen coverage.
//
//	go run ./examples/coverage
package main

import (
	"fmt"
	"log"
	"math/rand"

	"github.com/cleatonxyz/conformal"
)

func main() {
	rng := rand.New(rand.NewSource(42))

	// A model that is fine for small x and bad for large x. We never tell the
	// package any of this — it only ever sees residuals.
	truth := func(x float64) float64 { return 3*x + 2 }
	predict := func(x float64) float64 { return 3*x + 2 + rng.NormFloat64()*(0.5+2*x) }

	const nCal, nTest = 1000, 5000
	calA := make([]float64, nCal)
	calP := make([]float64, nCal)
	calSigma := make([]float64, nCal)
	for i := range calA {
		x := rng.Float64() * 5
		calP[i] = predict(x)
		calA[i] = truth(x)
		calSigma[i] = 0.5 + 2*x // difficulty estimate
	}

	split := conformal.NewSplit()
	if err := split.Calibrate(calA, calP); err != nil {
		log.Fatal(err)
	}
	norm := conformal.NewNormalized()
	if err := norm.Calibrate(calA, calP, calSigma); err != nil {
		log.Fatal(err)
	}

	const alpha = 0.1
	testA := make([]float64, nTest)
	splitIv := make([]conformal.Interval, nTest)
	normIv := make([]conformal.Interval, nTest)
	for i := range testA {
		x := rng.Float64() * 5
		p := predict(x)
		testA[i] = truth(x)
		sigma := 0.5 + 2*x
		var err error
		if splitIv[i], err = split.Interval(p, alpha); err != nil {
			log.Fatal(err)
		}
		if normIv[i], err = norm.Interval(p, sigma, alpha); err != nil {
			log.Fatal(err)
		}
	}

	sc, err := conformal.Evaluate(splitIv, testA, alpha)
	if err != nil {
		log.Fatal(err)
	}
	nc, err := conformal.Evaluate(normIv, testA, alpha)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("split      :", sc)
	fmt.Println("normalized :", nc)
	fmt.Println()
	fmt.Printf("Both land near the target (gaps %+.3f and %+.3f — coverage is itself a\n", sc.Gap(), nc.Gap())
	fmt.Printf("random quantity). The normalized one gets there on a smaller median width\n")
	fmt.Printf("(%.2f vs %.2f) by spending width only where the model is weak.\n", nc.MedWide, sc.MedWide)

	need, err := conformal.MinCalibrationSize(0.01)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\n99%% coverage would need at least %d calibration points.\n", need)
}
