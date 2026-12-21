/** Short hover help for dashboard controls. */

export const HELP: Record<string, string> = {
  event_modal: "Already contains ON/OFF spikes, so image coding is disabled.",
  event_steps: "Event recordings define their own time bins.",
  event_availability:
    "Requires the optional events extra: pip install -e \".[events]\".",
  event_training: "Trains directly on ON/OFF event bins without re-encoding.",
  coding: "How brightness converts to spikes (rate, latency, delta, random).",
  num_steps: "Number of simulated time steps per sample.",
  subset: "Dataset reduction factor (10 uses 1/10 of samples).",
  batch_size: "Samples processed per batch.",
  interval_ms: "Delay between animation frames in milliseconds.",
  input_size: "Optional HxW shape (e.g. 32x28). Blank uses 28x28.",
  animate_hidden: "Overlay hidden-layer activations during playback.",
  gain: "Scales firing probability for rate coding.",
  vector_value: "Constant input value for the Bernoulli demo vector.",
  tau: "RC time constant for latency coding. Higher means later spikes.",
  threshold: "Minimum membrane value required to fire.",
  linear: "Use linear latency timing instead of a log curve.",
  normalize: "Scale spike times across all time steps.",
  clip: "Drop sub-threshold spikes instead of placing them last.",
  delta_threshold: "Minimum change needed to emit a delta spike.",
  random_scale: "Max random spiking probability.",
  dataset: "Dataset used for viewing and training. Resets sample index to 0.",
  sample_index: "Select which sample to display and score.",
  inference: "Predicted class, confidence, and output spikes for this sample.",
  trajectory:
    "Mean membrane potential U[t] and input current I[t] (Educational mode).",
  nir_graph:
    "Exported NIR layer graph. Dashed edges carry a time delay.",
  nir_validation:
    "Compares the exported NIR graph against the model layer by layer.",
  metrics: "Firing rate, sparsity, and ISI stats (Educational mode).",
  encoding_report: "Firing rate, sparsity, and decoded reconstruction check.",
  surrogate_curve: "Backward-pass derivative dS/dU used only during training.",
  benchmark: "Times forward and backward passes on this machine.",
  benchmark_compiled: "Shows whether torch.compile ran or fell back.",
  benchmark_memory: "Peak CPU or GPU memory during the benchmark.",
  energy: "Estimated energy and ops for the selected target.",
  time_cursor: "Scrub or play all rasters and readouts together.",
  activity: "Input, hidden (sorted by rate), and output spike rasters.",
  tour: "Guided walkthroughs for the dashboard.",
  targets: "Available deployment targets and SDK status.",
  deployment_report:
    "Shows supported, substituted, and unsupported nodes for this target.",
  hub: "Browse, inspect, and load pretrained models.",
};

export const TRAIN_HELP: Record<string, string> = {
  dataset: "Dataset used for training. Updates output class count automatically.",
  hidden: "Hidden-layer neuron count.",
  beta: "LIF membrane decay rate. Higher keeps state longer.",
  lr: "Adam learning rate.",
  epochs: "Full passes over the training subset.",
  num_steps: "Time steps simulated per sample.",
  subset: "Dataset reduction factor. Higher trains faster with less data.",
  batch_size: "Samples per training batch.",
  device: "Auto picks whichever of CPU or GPU is faster for this model.",
  mode: "Educational records state traces. Production skips capture.",
  topology: "Network architecture preset.",
  neuron: "Default spiking neuron model for every layer.",
  surrogate: "Gradient approximation used for backprop through spikes.",
  stage_neurons: "Override the neuron model for a specific stage.",
  resources: "Host RAM and GPU VRAM usage.",
  input_mode: "Whether the checkpoint expects spike codes or raw pixels.",
  compatibility:
    "Warns when current settings differ from the loaded checkpoint.",
};
