use godot::prelude::*;

// ============================================================================
// Activation Functions
// ============================================================================

trait Activation {
    fn forward(&self, x: f32) -> f32;
    fn backward(&self, x: f32) -> f32;
}

struct ReLU;
impl Activation for ReLU {
    fn forward(&self, x: f32) -> f32 { f32::max(x, 0.0) }
    fn backward(&self, _x: f32) -> f32 { if _x > 0.0 { 1.0 } else { 0.0 } }
}

struct Sigmoid;
impl Activation for Sigmoid {
    fn forward(&self, x: f32) -> f32 {
        let exp_neg = (-x).exp();
        1.0 / (1.0 + exp_neg)
    }
    fn backward(&self, x: f32) -> f32 {
        let s = self.forward(x);
        s * (1.0 - s)
    }
}

struct Tanh;
impl Activation for Tanh {
    fn forward(&self, x: f32) -> f32 { x.tanh() }
    fn backward(&self, _x: f32) -> f32 { 1.0 - (_x.tanh()).powi(2) }
}

// ============================================================================
// Neural Network Layer with Training
// ============================================================================

#[derive(GodotClass)]
#[class(base=RefCounted)]
struct Linear {
    #[base]
    base: Base<RefCounted>,
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    cached_weights: Vec<f32>,
    activation: std::rc::Rc<dyn Activation>,
    learning_rate: f32,
    epochs_completed: u32,
    loss_history: Vec<f32>,
}

#[godot_api]
impl IRefCounted for Linear {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            inputs: 4,
            outputs: 4,
            weights: Vec::new(),
            cached_weights: Vec::new(),
            activation: Rc::new(ReLU),
            learning_rate: 0.01,
            epochs_completed: 0,
            loss_history: Vec::new(),
        }
    }
}

#[godot_api]
impl Linear {
    #[func]
    fn forward(&self, ins: Vec<f32>) -> Vec<f32> {
        let mut outs: Vec<f32> = Vec::new();
        for y in 0..self.outputs {
            let mut out: f32 = 0.0;
            for x in 0..self.inputs {
                out += ins[x] * (self.weights[x * self.outputs + y]);
            }
            outs.push(self.activation.forward(out));
        }
        outs
    }

    #[func]
    fn set_io(&mut self, i: u32, o: u32) {
        self.inputs = i as usize;
        self.outputs = o as usize;
        if self.weights.len() != self.inputs * self.outputs {
            self.weights = vec![0.0; self.inputs * self.outputs];
            self.cached_weights = self.weights.clone();
        }
    }

    #[func]
    fn set_weights(&mut self, weights: Vec<f32>) {
        self.cached_weights = self.weights.clone();
        self.weights = weights;
    }

    #[func]
    fn edit_weights(&mut self, weights: Vec<f32>) {
        self.cached_weights = self.weights.clone();
        for (x, w) in weights.iter().enumerate() {
            self.weights[x] += *w;
        }
    }

    #[func]
    fn get_weights(&self) -> Vec<f32> {
        self.weights.clone()
    }

    #[func]
    fn get_old_weights(&self) -> Vec<f32> {
        self.cached_weights.clone()
    }

    #[func]
    fn set_activation(&mut self, activation: Gd) {
        let a = activation.as::<Any>().unwrap();
        self.activation = Rc::new(a);
    }

    #[func]
    fn get_activation(&self) -> Gd {
        Gd::new_any_ref(&self.activation)
    }

    #[func]
    fn set_learning_rate(&mut self, lr: f32) {
        self.learning_rate = lr;
    }

    #[func]
    fn get_learning_rate(&self) -> f32 {
        self.learning_rate
    }

    #[func]
    fn get_loss_history(&self) -> Vec<f32> {
        self.loss_history.clone()
    }

    #[func]
    fn clear_loss_history(&mut self) {
        self.loss_history.clear();
    }

    // ========================================================================
    // Training Functions
    // ========================================================================

    #[func]
    fn train_step(&mut self, ins: Vec<f32>, targets: Vec<f32>) {
        let mut loss: f32 = 0.0;
        let predictions = self.forward(ins.clone());

        // MSE loss
        for i in 0..self.outputs {
            let diff = predictions[i] - targets[i];
            loss += diff * diff;
        }
        loss /= self.outputs as f32;

        // Backward pass (simple MSE gradient)
        for y in 0..self.outputs {
            let pred = predictions[y];
            let target = targets[y];
            let error = (pred - target) * 2.0 / self.outputs as f32;
            let act_grad = self.activation.backward(pred);

            for x in 0..self.inputs {
                let idx = x * self.outputs + y;
                self.weights[idx] -= self.learning_rate * error * act_grad * ins[x];
            }
        }

        self.cached_weights = self.weights.clone();
        self.loss_history.push(loss);
        self.epochs_completed += 1;
    }

    #[func]
    fn train(&mut self, train_data: Vec<(Vec<f32>, Vec<f32>)>, epochs: u32, verbose: bool) {
        for epoch in 0..epochs {
            for (ins, targets) in train_data {
                self.train_step(ins, targets);
            }
            if verbose && (epoch + 1) % 10 == 0 {
                let avg_loss = self.loss_history[self.loss_history.len() - epochs as usize..].iter().sum::<f32>() / (epochs as f32);
                godot_println!("Epoch {}: avg_loss = {}", epoch + 1, avg_loss);
            }
        }
    }

    #[func]
    fn get_epochs_completed(&self) -> u32 {
        self.epochs_completed
    }

    #[func]
    fn get_last_loss(&self) -> Option<f32> {
        self.loss_history.last().copied()
    }
}

// ============================================================================
// Neural Network Utility Functions
// ============================================================================

fn xavier_init(inputs: usize, outputs: usize) -> Vec<f32> {
    let scale = (2.0 / (inputs as f32 + outputs as f32)).sqrt();
    (0..inputs * outputs).map(|_| rand::random::<f32>() * scale * 2.0 - scale).collect()
}

fn mse_loss(predictions: &[f32], targets: &[f32]) -> f32 {
    let len = predictions.len();
    predictions.iter().zip(targets.iter()).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / len as f32
}

fn identity_activation() -> std::rc::Rc<dyn Activation> {
    Rc::new(|x| x)
}

// ============================================================================
// GDExtension
// ============================================================================

struct EllaNN;

#[gdextension]
unsafe impl ExtensionLibrary for EllaNN {}
