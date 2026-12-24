fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

fn main() {
    // The weights are the ones learned in the previous case/sample (5_...).
    let w0: f32 = 0.2;
    let w1: f32 = 0.1;
    let b: f32 = -0.2;

    let x: [[f32; 2]; 4] = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];

    println!("AND gate with sigmoid activation:");

    for sample in &x {
        let z = w0 * sample[0] + w1 * sample[1] + b;
        let y = sigmoid(z);

        println!(
            "  {:.0}, {:.0}  ->  z={:6.3}  sigmoid={:.4}",
            sample[0], sample[1], z, y
        );
    }

    // Show the derivative at each point
    println!("\nSigmoid derivative at each point:");

    for sample in &x {
        let z = w0 * sample[0] + w1 * sample[1] + b;
        let sig = sigmoid(z);
        let dsig = sig * (1.0 - sig);

        println!(
            "  {:.0}, {:.0}  ->  sigmoid={:.4}  derivative={:.4}",
            sample[0], sample[1], sig, dsig
        );
    }
}
