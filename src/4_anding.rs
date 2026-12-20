/// ----------------------------------------------------
/// With the hand picked weights (1, 1) and bias (-1.5),
/// the perceptron behaves like an AND gate.
/// ----------------------------------------------------

struct Perceptron {
    w: [f32; 2], // Weights (fixed at 2 inputs)
    b: f32,      // Bias
}

fn step_function(z: f32) -> f32 {
    if z >= 0.0 { 1.0 } else { 0.0 }
}

fn forward(p: &Perceptron, x0: f32, x1: f32) -> f32 {
    let z = p.w[0] * x0 + p.w[1] * x1 + p.b;
    step_function(z)
}

fn main() {
    let p = Perceptron {
        w: [1.0, 1.0],
        b: -1.5,
    };
    println!("\t 0 and 0 = {}", forward(&p, 0.0, 0.0));
    println!("\t 0 and 1 = {}", forward(&p, 0.0, 1.0));
    println!("\t 1 and 0 = {}", forward(&p, 1.0, 0.0));
    println!("\t 1 and 1 = {}", forward(&p, 1.0, 1.0));
}
