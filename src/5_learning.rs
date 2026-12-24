/// ----------------------------------------------------
/// A perceptron that learns from the training data. It
/// starts with all weights at zero.
/// ----------------------------------------------------

struct Perceptron {
    /// The weights (fixed at 2 inputs).
    w: [f32; 2],

    /// The bias.
    b: f32,
}

fn step_function(z: f32) -> f32 {
    if z >= 0.0 { 1.0 } else { 0.0 }
}

fn forward(p: &Perceptron, x0: f32, x1: f32) -> f32 {
    let z = p.w[0] * x0 + p.w[1] * x1 + p.b;
    step_function(z)
}

fn main() {
    // Training data (AND gate).
    let x: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let t: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    let mut p = Perceptron {
        w: [0.0, 0.0],
        b: -0.0,
    };

    let lr: f32 = 0.1; // learning rate

    for epoch in 0..20 {
        let mut errors = 0;
        for s in 0..4 {
            let y = forward(&p, x[s][0], x[s][1]);
            let err = t[s] - y;
            if err != 0.0 {
                errors += 1;
                for i in 0..2 {
                    p.w[i] += lr * err * x[s][i];
                }
                p.b += lr * err;
            }
        }

        println!(
            "epoch {:2}   errors={}   w0={:.2}   w1={:.2}   b={:.2}",
            epoch + 1,
            errors,
            p.w[0],
            p.w[1],
            p.b
        );

        if errors == 0 {
            println!("Converged!");
            break;
        }
    }

    println!("\nVerification:");

    for s in 0..4 {
        println!(
            "   {} AND {} = {}   (expected {})",
            x[s][0],
            x[s][1],
            forward(&p, x[s][0], x[s][1]),
            t[s]
        );
    }
}
