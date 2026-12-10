fn primes(n: i64) -> i64 {
    let mut c = 0i64;
    let mut i = 2i64;
    while i < n {
        let mut p = 1i64;
        let mut d = 2i64;
        while p != 0 && d * d <= i {
            if i % d == 0 {
                p = 0;
            } else {
                d += 1;
            }
        }
        if p != 0 {
            c += 1;
        }
        i += 1;
    }
    c
}

fn main() {
    let n: i64 = std::env::var("N").unwrap().parse().unwrap();
    println!("{}", primes(n));
}
