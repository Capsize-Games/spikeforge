import type { TourLesson } from "./types";

/** First-load orientation walkthrough (also replayable from the tour menu). */
export const WELCOME_LESSON: TourLesson = {
  id: "welcome",
  name: "Getting Started",
  summary: "Load a pretrained model and read the live viewer.",
  steps: [
    {
      title: "Move between workspaces",
      section: "Sidebar",
      body:
        "Use the left rail to switch between Model & Data, Viewer, " +
        "Training & Analysis, Hub, Energy & Deployment, and Pipeline. " +
        "Your loaded model stays active when you change tabs.",
      target: '[data-tour="nav-rail"]',
    },
    {
      title: "Load a pretrained model",
      section: "Hub",
      body:
        "Click \"load & test\" on any model marked ready to test " +
        "(MNIST, Fashion-MNIST, or KMNIST). It loads in memory and " +
        "opens the Viewer with live predictions.",
      target: '[data-tour="hub"]',
    },
    {
      title: "Input image and spike frame",
      section: "Viewer",
      body:
        "Shows the raw sample next to the spike frame at the current " +
        "time step and its rate-coded reconstruction. Use the playback " +
        "bar at the bottom to step through time or switch samples.",
      target: '[data-tour="input-raster"]',
    },
    {
      title: "Spikes across layers",
      section: "Viewer",
      body:
        "Three raster plots track every spike over time: input pixels, " +
        "hidden neurons (sorted by firing rate), and output classes " +
        "(highlighting the true label and prediction).",
      target: '[data-tour="network-activity"]',
    },
    {
      title: "Live prediction",
      section: "Viewer",
      body:
        "Shows the predicted class, confidence, and per-class spike " +
        "counts for the current sample. Toggle auto-predict here. The " +
        "panels below inspect membrane state and NIR graph export.",
      target: '[data-tour="prediction"]',
    },
    {
      title: "More walkthroughs",
      section: "Top bar",
      body:
        "Click this icon anytime to replay Getting Started or open " +
        "short lessons on encoding, neuron models, training, CNNs, " +
        "recurrence, and NIR export.",
      target: '[data-tour="tour-launcher"]',
    },
  ],
};
