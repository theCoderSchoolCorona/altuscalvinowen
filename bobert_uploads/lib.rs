use godot::prelude::*;

#[derive(GodotClass)]
#[class(base=RefCounted)]
struct Linear {
    #[base]
    base: Base<RefCounted>,
    inputs: usize,
    outputs: usize,
    weights: Vec<f32>,
    cached_weights: Vec<f32>
}

#[godot_api]
impl IRefCounted for Linear {
    fn init(base: Base<RefCounted>) -> Self {
        Self {
            base,
            inputs: 4,
            outputs: 4,
            weights: Vec::new(),
            cached_weights: Vec::new()
        }
    }
}

#[godot_api]
impl Linear {
    #[func]
    fn run(&self, ins: Vec<f32>) -> Vec<f32>{
        let mut outs: Vec<f32> = Vec::new();
        for y in 0..self.outputs{ // What input
            let mut out: f32 = 0.0;
            for x in 0..self.inputs{ // What output
                out += ins[x] * (self.weights[x*self.outputs + y]);
            }
            outs.push(out);
        }
        return outs;
    }
    #[func]
    fn set_io(&mut self, i: u32, o: u32) {
        self.inputs = i as usize;
        self.outputs = o as usize;
    }
    #[func]
    fn set_weights(&mut self, weights: Vec<f32>) {
        self.cached_weights = self.weights.clone();
        self.weights = weights;
    }
    #[func]
    fn edit_weights(&mut self, weights: Vec<f32>) {
        self.cached_weights = self.weights.clone();
        for (x,w) in weights.iter().enumerate(){
            self.weights[x] += w;
        }
    }
    #[func]
    fn get_weights(&self) -> Vec<f32>{
        return self.weights.clone();
    }
    #[func]
    fn get_old_weights(&self) -> Vec<f32>{
        return self.cached_weights.clone();
    }
}

struct EllaNG;

#[gdextension]
unsafe impl ExtensionLibrary for EllaNG {}