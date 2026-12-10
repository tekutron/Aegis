package main

import (
	"fmt"
	"os"
	"strconv"
)

func primes(n int64) int64 {
	var c int64
	for i := int64(2); i < n; i++ {
		p := int64(1)
		d := int64(2)
		for p != 0 && d*d <= i {
			if i%d == 0 {
				p = 0
			} else {
				d++
			}
		}
		if p != 0 {
			c++
		}
	}
	return c
}

func main() {
	n, _ := strconv.ParseInt(os.Getenv("N"), 10, 64)
	fmt.Println(primes(n))
}
