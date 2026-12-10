fn sum(n: i64) -> i64 {
    let mut s = 0i64;
    let mut i = 0i64;
    while i < n {
        s += i;
        i += 1;
    }
    s
}

fn main() {
    let n: i64 = std::env::var("N").unwrap().parse().unwrap();
    println!("{}", sum(n));
}
