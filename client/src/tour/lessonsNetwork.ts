import type { TourLesson } from "./types";

/** Network-side lessons: neurons, training, topologies, and NIR. */
export const NETWORK_LESSONS: TourLesson[] = [
  {
    id: "snn",
    name: "Neuron Models & State",
    summary: "Pick a neuron model and plot membrane traces.",
    steps: [
      {
        title: "Choose a neuron type",
        section: "Model & Data",
        body:
          "Applies to every spiking stage on the next training run: " +
          "leaky (classic LIF), lapicque, alpha, synaptic, or " +
          "recurrent.",
        target: '[data-tour="neuron"]',
      },
      {
        title: "Enable educational mode",
        section: "Top bar",
        body:
          "Switch from Production to Educational to record per-step " +
          "membrane potential U[t] and input current I[t]. Production " +
          "skips capture to run faster.",
        target: '[data-tour="mode-toggle"]',
      },
      {
        title: "Capture neuron state",
        section: "Viewer",
        body:
          "In the Neuron state panel, click ↻ to record U[t] and I[t] " +
          "for the loaded model. Requires Educational mode.",
        target: '[data-tour="trajectory"]',
      },
      {
        title: "Read the trace",
        section: "Viewer",
        body:
          "Select a stage to plot mean membrane potential U[t] against " +
          "input current I[t]. Sharp drops in U[t] mark spike resets.",
        target: '[data-tour="trajectory-chart"]',
        absentNote:
          "Switch to Educational mode, load a model, then click ↻ in " +
          "the Neuron state panel.",
      },
    ],
  },
  {
    id: "training",
    name: "Training & Surrogates",
    summary: "Set surrogate gradients and watch live training metrics.",
    steps: [
      {
        title: "Pick a surrogate gradient",
        section: "Model & Data",
        body:
          "Spikes have no usable derivative, so training substitutes " +
          "this smooth curve for backpropagation. Inference still runs " +
          "discrete spikes.",
        target: '[data-tour="surrogate"]',
      },
      {
        title: "Plot the derivative",
        section: "Training & Analysis",
        body:
          "Select a named surrogate and click ↻ to plot dS/dU. Narrow " +
          "peaks keep gradients sharp; wider curves pass gradients to " +
          "more neurons.",
        target: '[data-tour="surrogate-curve"]',
        absentNote:
          "Pick a named surrogate in Surrogate derivative and click ↻ " +
          "to plot it. The built-in default has no plotted curve.",
      },
      {
        title: "Start or stop training",
        section: "Model & Data",
        body:
          "Train model builds a fresh network from the current settings " +
          "and streams progress. Stop halts training without clearing " +
          "earlier metrics. Disabled on the public read-only demo.",
        target: '[data-tour="train-controls"]',
      },
      {
        title: "Watch live metrics",
        section: "Training & Analysis",
        body:
          "Shows step, epoch, training loss, and test accuracy as " +
          "batches finish. Compare train and test accuracy to spot " +
          "overfitting.",
        target: '[data-tour="training-live"]',
        absentNote:
          "No run yet. On a local dashboard, click Train model in " +
          "Model & Data to populate live metrics.",
      },
    ],
  },
  {
    id: "cnn",
    name: "Spiking CNNs",
    summary: "Convolutional layers and the exported topology graph.",
    steps: [
      {
        title: "Select conv_net",
        section: "Model & Data",
        body:
          "conv_net replaces the flat hidden layer with shared " +
          "convolutional and pooling stages. Load a pretrained " +
          "conv_net from the Hub to inspect one right away.",
        target: '[data-tour="topology"]',
      },
      {
        title: "Export the topology graph",
        section: "Viewer",
        body:
          "Click ↻ in Topology graph to draw the active model's " +
          "layers and connections directly from its TopologySpec.",
        target: '[data-tour="nir-graph"]',
      },
      {
        title: "Inspect conv and pool nodes",
        section: "Viewer",
        body:
          "Trace the path from input through conv and pooling stages " +
          "to the class readout.",
        target: '[data-tour="nir-graph-view"]',
        absentNote:
          "Click ↻ in the Topology graph panel to export the active " +
          "topology.",
      },
    ],
  },
  {
    id: "recurrent",
    name: "Recurrent SNNs",
    summary: "Feedback loops and delayed edges across time steps.",
    steps: [
      {
        title: "Select recurrent_net",
        section: "Model & Data",
        body:
          "recurrent_net feeds a spiking layer back into itself across " +
          "time steps, adding short-term memory. You can also load " +
          "mnist / recurrent_net from the Hub.",
        target: '[data-tour="topology"]',
      },
      {
        title: "Find the feedback edge",
        section: "Viewer",
        body:
          "Click ↻ in Topology graph to render it. Recurrent loops arc " +
          "out from the main column, and dashed edges carry a one-step " +
          "time delay.",
        target: '[data-tour="nir-graph"]',
      },
    ],
  },
  {
    id: "nir",
    name: "NIR Export & Benchmarks",
    summary: "Export NIR, check numerical drift, and time this machine.",
    steps: [
      {
        title: "Export the NIR graph",
        section: "Viewer",
        body:
          "Click ↻ in Topology graph to convert the active model into " +
          "a Neuromorphic Intermediate Representation (NIR) graph.",
        target: '[data-tour="nir-graph"]',
      },
      {
        title: "Check numerical drift",
        section: "Viewer",
        body:
          "Click ↻ in NIR drift validation to run the exported graph " +
          "through the standalone reference interpreter and compare " +
          "spikes and membrane values layer by layer.",
        target: '[data-tour="nir-validation"]',
        absentNote:
          "Click ↻ in NIR drift validation to compare the exported " +
          "graph against the reference interpreter.",
      },
      {
        title: "Benchmark this machine",
        section: "Training & Analysis",
        body:
          "Click Run benchmark to time forward and backward passes on " +
          "a small fixture. Reports ms/step, steps/s, peak memory, and " +
          "whether torch.compile engaged.",
        target: '[data-tour="benchmark"]',
      },
    ],
  },
];
