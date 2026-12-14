#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bench/out
node --experimental-strip-types bench/compile.mjs
gcc -O2 -o bench/out/sum-xae bench/out/sum.s bench/readn.c
gcc -O2 -o bench/out/primes-xae bench/out/primes.s bench/readn.c
gcc -O2 -o bench/out/fib-xae bench/out/fib.s bench/readn.c
gcc -O2 -o bench/out/sum-c bench/sum.c
gcc -O2 -o bench/out/primes-c bench/primes.c
gcc -O2 -o bench/out/fib-c bench/fib.c
rustc -C opt-level=2 -C overflow-checks=on -o bench/out/sum-rust-ovf bench/sum.rs
rustc -C opt-level=2 -C overflow-checks=off -o bench/out/sum-rust bench/sum.rs
rustc -C opt-level=2 -C overflow-checks=on -o bench/out/primes-rust bench/primes.rs
rustc -C opt-level=2 -C overflow-checks=on -o bench/out/fib-rust bench/fib.rs
go build -o bench/out/sum-go bench/sum.go
go build -o bench/out/primes-go bench/primes.go
go build -o bench/out/fib-go bench/fib.go

# hyperfine times the whole process, startup included. Box-on runs are often
# under a millisecond, so those means are not in-process function times.
# bench/timefn.c clocks only the compiled function.
run() {
  local name="$1" n="$2"
  shift 2
  echo "## $name  N=$n"
  N="$n" hyperfine --shell=none --warmup 1 --runs 5 --export-json "bench/out/${name}.json" "$@"
}

run sum 130000000 \
  -n xae ./bench/out/sum-xae \
  -n 'c -O2' ./bench/out/sum-c \
  -n 'rust overflow' ./bench/out/sum-rust-ovf \
  -n 'rust no overflow' ./bench/out/sum-rust \
  -n go ./bench/out/sum-go
run primes 200000 \
  -n xae ./bench/out/primes-xae \
  -n 'c -O2' ./bench/out/primes-c \
  -n rust ./bench/out/primes-rust \
  -n go ./bench/out/primes-go
run fib 32 \
  -n xae ./bench/out/fib-xae \
  -n 'c -O2' ./bench/out/fib-c \
  -n rust ./bench/out/fib-rust \
  -n go ./bench/out/fib-go
