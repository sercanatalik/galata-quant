//! `cargo run --release --example fit_file -- <file> <garch|gjr> <t|normal>`:
//! fit one series (a number a line, returns × 100) and print the result.
use galata_quant::garch::{self, Dist, Model, Spec};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let y: Vec<f64> = std::fs::read_to_string(&args[1])
        .expect("a file")
        .lines()
        .map(|l| l.trim().parse().expect("a number"))
        .collect();
    let model = if args[2] == "gjr" {
        Model::Gjr
    } else {
        Model::Garch
    };
    let dist = if args[3] == "t" {
        Dist::StudentsT
    } else {
        Dist::Normal
    };
    let t0 = std::time::Instant::now();
    let fit = garch::fit(Spec { model, dist }, &y, 2).expect("a fit");
    println!(
        "loglik {:.9} params {:?} converged {} in {:?}",
        fit.at.loglik,
        fit.params,
        fit.converged,
        t0.elapsed()
    );
}
