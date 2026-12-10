fn fib(n: i64) -> i64 {
    if n < 2 {
        return n;
    }
    fib(n - 1) + fib(n - 2)
}

fn main() {
    let n: i64 = std::env::var("N").unwrap().parse().unwrap();
    println!("{}", fib(n));
}
