import type { TourLesson } from "./types";

/** Network-side lessons: neurons, training, topologies, and NIR. */
export const NETWORK_LESSONS: TourLesson[] = [
  {
    id: "snn",
    name: "Neuron Models & State",
    summary: "Plot membrane potential over time.",
    steps: [
      {
        title: "Pick a neuron",
        section: "Model & Data",
        body: "Choose the spiking neuron used for the next training run.",
        target: '[data-tour="neuron"]',
      },
      {
        title: "Turn on Educational mode",
        section: "Top bar",
        body: "Educational mode records membrane state. Production skips it.",
        target: '[data-tour="mode-toggle"]',
      },
      {
        title: "Capture state",
        section: "Viewer",
        body: "Click ↻ to record membrane potential and current.",
        target: '[data-tour="trajectory"]',
      },
      {
        title: "Read the trace",
        section: "Viewer",
        body: "Sharp drops in membrane potential show spike resets.",
        target: '[data-tour="trajectory-chart"]',
        absentNote:
          "Switch to Educational mode, load a model, then click ↻.",
      },
    ],
  },
  {
    id: "training",
    name: "Training & Surrogates",
    summary: "Train a model and watch metrics.",
    steps: [
      {
        title: "Pick a surrogate",
        section: "Model & Data",
        body: "Choose the smooth gradient used during training.",
        target: '[data-tour="surrogate"]',
      },
      {
        title: "Plot the curve",
        section: "Training & Analysis",
        body: "Select a named surrogate and click ↻ to see its curve.",
        target: '[data-tour="surrogate-curve"]',
        absentNote: "Pick a named surrogate and click ↻.",
      },
      {
        title: "Train or stop",
        section: "Model & Data",
        body: "Start or stop training here. Disabled on the public demo.",
        target: '[data-tour="train-controls"]',
      },
      {
        title: "Live metrics",
        section: "Training & Analysis",
        body: "Tracks loss and accuracy while training runs.",
        target: '[data-tour="training-live"]',
        absentNote: "Run training on a local dashboard to see live metrics.",
      },
    ],
  },
  {
    id: "cnn",
    name: "Spiking CNNs",
    summary: "Inspect convolutional layers.",
    steps: [
      {
        title: "Pick conv_net",
        section: "Model & Data",
        body: "Uses conv and pool layers. Load one from the Hub to try it.",
        target: '[data-tour="topology"]',
      },
      {
        title: "Export graph",
        section: "Viewer",
        body: "Click ↻ to draw the model's layers and connections.",
        target: '[data-tour="nir-graph"]',
      },
      {
        title: "Inspect layers",
        section: "Viewer",
        body: "Follow input through conv and pool stages to the output.",
        target: '[data-tour="nir-graph-view"]',
        absentNote: "Click ↻ in Topology graph first.",
      },
    ],
  },
  {
    id: "recurrent",
    name: "Recurrent SNNs",
    summary: "Spot feedback loops in the graph.",
    steps: [
      {
        title: "Pick recurrent_net",
        section: "Model & Data",
        body: "Feeds a layer back into itself for memory across time.",
        target: '[data-tour="topology"]',
      },
      {
        title: "Find the loop",
        section: "Viewer",
        body: "Click ↻. Dashed edges mark delayed feedback loops.",
        target: '[data-tour="nir-graph"]',
      },
    ],
  },
  {
    id: "nir",
    name: "NIR & Benchmarks",
    summary: "Export graphs, check drift, time speed.",
    steps: [
      {
        title: "Export NIR graph",
        section: "Viewer",
        body: "Click ↻ to export the model as a NIR graph.",
        target: '[data-tour="nir-graph"]',
      },
      {
        title: "Check drift",
        section: "Viewer",
        body: "Click ↻ to compare the exported graph against the model.",
        target: '[data-tour="nir-validation"]',
        absentNote: "Click ↻ in NIR drift validation.",
      },
      {
        title: "Benchmark",
        section: "Training & Analysis",
        body: "Click Run benchmark to time speed and memory on this machine.",
        target: '[data-tour="benchmark"]',
      },
    ],
  },
];
