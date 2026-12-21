export interface LearnItem {
  title: string;
  badge?: string;
  body: string;
  example?: string;
}

export interface LearnTopic {
  id: string;
  title: string;
  summary: string;
  items: LearnItem[];
  code?: string;
  links?: { label: string; href: string }[];
}

export const LEARN_TOPICS: LearnTopic[] = [
  {
    id: "basics",
    title: "Start here",
    summary: "What spiking neural networks are and how this dashboard works.",
    items: [
      {
        title: "What is an SNN?",
        body:
          "A standard neural net passes decimal numbers through every layer. " +
          "A spiking neural network (SNN) sends short on/off pulses over time. " +
          "Quiet parts stay quiet, which saves power on event-driven chips.",
      },
      {
        title: "What you can do here",
        body:
          "Open Hub and click \"load & test\" on a ready model to see live " +
          "predictions and spike plots in Viewer. Switch back here anytime " +
          "a term is unfamiliar.",
      },
      {
        title: "Public demo vs. local",
        body:
          "This public demo runs pretrained models safely in memory. " +
          "Training, saving, and downloading models work when you run " +
          "Spikeforge on your own machine.",
      },
    ],
  },
  {
    id: "concepts",
    title: "Key concepts",
    summary: "Plain definitions for terms you see in the dashboard.",
    items: [
      {
        title: "Spike",
        body:
          "A single 1 (fired) or 0 (silent) pulse at one time step. " +
          "A neuron only fires when enough input builds up.",
      },
      {
        title: "Time steps",
        body:
          "How many ticks the network watches one input. " +
          "More steps give finer timing but take longer to run.",
      },
      {
        title: "Encoding",
        body:
          "Turns regular values (like pixels) into spikes. " +
          "Rate = how often it fires. Latency = how soon. " +
          "Delta = fires only when the value changes.",
      },
      {
        title: "Neuron model",
        body:
          "Sets how a neuron charges up and resets after firing. " +
          "Start with leaky (classic LIF): input charges it, it leaks a " +
          "little each step, and it fires when full.",
      },
      {
        title: "Surrogate gradient",
        body:
          "Spikes jump straight from 0 to 1, so normal math sees zero slope " +
          "and learning gets stuck. During training we swap in a smooth fake " +
          "slope (the surrogate) so weights can update. Testing still uses " +
          "real spikes.",
        example:
          "Analogy: using a smooth ramp on paper to steer down a staircase.",
      },
      {
        title: "Beta (decay)",
        body:
          "How much charge a neuron keeps between time steps. " +
          "Higher beta remembers earlier input longer.",
      },
      {
        title: "Threshold",
        body:
          "The voltage needed to trigger a spike. Higher values make " +
          "neurons fire less often.",
      },
      {
        title: "Educational vs. Production mode",
        body:
          "Educational records neuron voltage and current so you can plot " +
          "them. Production skips recording to run faster.",
      },
      {
        title: "NIR & drift check",
        body:
          "NIR is a shared format for moving models between tools and chips. " +
          "Drift validation runs both versions to check they match.",
      },
    ],
  },
  {
    id: "models",
    title: "Hub models",
    summary: "What each pretrained model does and where it fits.",
    items: [
      {
        title: "MNIST (digits 0–9)",
        badge: "ready to test",
        body:
          "conv_net 97.13% · fc_legacy 94.29% · recurrent_net 92.46% · " +
          "fc_small 92.16%. Best starting point for testing.",
        example: "Real-world parallel: reading meters, forms, or labels.",
      },
      {
        title: "Fashion-MNIST (clothing)",
        badge: "ready to test",
        body:
          "conv_net 83.9% · fc_legacy 75.55%. Harder shapes and shading " +
          "than digits.",
        example: "Real-world parallel: simple sorting on low-power cameras.",
      },
      {
        title: "KMNIST (Japanese characters)",
        badge: "ready to test",
        body:
          "conv_net 86.43% · fc_legacy 70.79%. Cursive strokes and curves.",
        example: "Real-world parallel: symbol and handwriting recognition.",
      },
      {
        title: "SHD (spoken digits)",
        badge: "inspect only",
        body:
          "conv1d_cuba 68.11%. Audio already turned into ear-like spikes.",
        example: "Real-world parallel: always-on wake words or commands.",
      },
      {
        title: "NASA MSL (spacecraft telemetry)",
        badge: "inspect only",
        body:
          "delta_lif_mlp 83.84% (F1 0.27). Flags unusual shifts using " +
          "delta spikes.",
        example:
          "Real-world parallel: battery, motor, or sensor fault alerts.",
      },
      {
        title: "RSI search policy",
        badge: "inspect only",
        body:
          "Tiny policy network (3/3 held-out tasks) that ranks search " +
          "candidates.",
        example: "Real-world parallel: fast, low-power control loops.",
      },
    ],
  },
  {
    id: "use-cases",
    title: "Real-world use",
    summary: "Where SNNs help, and when a normal model is better.",
    items: [
      {
        title: "Always-on audio",
        body:
          "Listening for a wake word or glass break continuously on a tiny " +
          "battery.",
      },
      {
        title: "Event cameras & robotics",
        body:
          "Reacting to motion as soon as pixels change instead of waiting " +
          "for full video frames.",
      },
      {
        title: "Sensor monitoring",
        body:
          "Delta coding only sends spikes when readings move, keeping " +
          "steady periods nearly free.",
      },
      {
        title: "When to skip SNNs",
        body:
          "For static photos on a regular GPU, a standard CNN is usually " +
          "faster and more accurate. SNNs pay off on sparse streams or " +
          "low-power event hardware.",
      },
    ],
  },
  {
    id: "train",
    title: "Train your own",
    summary: "Run Spikeforge locally in a few lines of Python.",
    items: [
      {
        title: "1. Install and train",
        body:
          "Run the quickstart below. The first run downloads MNIST and " +
          "trains a small spiking network in seconds.",
      },
      {
        title: "2. Check that neurons fire",
        body:
          "Open your model in Viewer with Educational mode on. If the " +
          "hidden layer stays silent, lower the threshold or raise gain.",
      },
      {
        title: "3. Export when ready",
        body:
          "Use NIR export to check portability across tools, or save a " +
          ".spkf bundle to serve standalone.",
      },
    ],
    code:
      "pip install spikeforge\n\n" +
      "python - <<'EOF'\n" +
      "from spikeforge import TrainingEngine\n\n" +
      "engine = TrainingEngine(\n" +
      "    dataset=\"mnist\", hidden=32, epochs=1, num_steps=5\n" +
      ")\n" +
      "for metrics in engine.train():\n" +
      "    last = metrics\n" +
      "print(last)\n" +
      "EOF",
    links: [
      { label: "Documentation", href: "https://docs.spikeforge.net/" },
      { label: "GitHub", href: "https://github.com/Capsize-Games/spikeforge" },
    ],
  },
];
