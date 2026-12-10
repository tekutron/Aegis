package main

import (
	"fmt"
	"os"
	"strconv"
)

func sum(n int64) int64 {
	var s int64
	for i := int64(0); i < n; i++ {
		s += i
	}
	return s
}

func main() {
	n, _ := strconv.ParseInt(os.Getenv("N"), 10, 64)
	fmt.Println(sum(n))
}
