import type { TourLesson } from "./types";

/** Input-side lessons: spike encoding and datasets. */
export const INPUT_LESSONS: TourLesson[] = [
  {
    id: "encoding",
    name: "Spike Encoding",
    summary: "Convert images to spikes and check reconstruction.",
    steps: [
      {
        title: "Pick a dataset",
        section: "Model & Data",
        body:
          "Choose which image dataset supplies samples for both the " +
          "Viewer and training.",
        target: '[data-tour="dataset"]',
      },
      {
        title: "Step through samples",
        section: "Model & Data",
        body:
          "Use prev/next to switch images. Each step re-encodes the " +
          "sample and updates the Viewer rasters.",
        target: '[data-tour="sample-index"]',
      },
      {
        title: "Choose a coding method",
        section: "Model & Data",
        body:
          "Rate maps brightness to firing frequency. Latency encodes " +
          "brightness as first-spike time. Delta fires on changes. " +
          "Random is a noise baseline.",
        target: '[data-tour="coding"]',
      },
      {
        title: "Compare image and spikes",
        section: "Viewer",
        body:
          "Shows the raw image, the current spike frame, and the " +
          "averaged reconstruction decoded from those spikes.",
        target: '[data-tour="input-raster"]',
      },
      {
        title: "Check the encoding report",
        section: "Training & Analysis",
        body:
          "Click ↻ in the Encoding report panel to measure firing rate, " +
          "sparsity, and reconstruction accuracy for the displayed " +
          "sample and coding.",
        target: '[data-tour="encoding-report"]',
        absentNote:
          "Connect to the server, then click ↻ in the Encoding report " +
          "panel on the Training & Analysis tab.",
      },
    ],
  },
  {
    id: "datasets",
    name: "Datasets & Events",
    summary: "Switch datasets and compare image vs. event data.",
    steps: [
      {
        title: "Select a dataset",
        section: "Model & Data",
        body:
          "Image datasets are resized to 28x28 grayscale and set the " +
          "output class count automatically. Event datasets require " +
          "the optional events extra (tonic).",
        target: '[data-tour="dataset"]',
      },
      {
        title: "Step through samples",
        section: "Model & Data",
        body:
          "Prev/next updates the displayed image, its spike train, and " +
          "the loaded model's prediction together.",
        target: '[data-tour="sample-index"]',
      },
      {
        title: "Image vs. event view",
        section: "Viewer",
        body:
          "Image datasets show grayscale pixels and encoded spikes. " +
          "Event datasets (N-MNIST, DVS128 Gesture, CIFAR10-DVS, SHD, " +
          "SSC) show ON/OFF polarity frames directly, and coding " +
          "controls are disabled.",
        target: '[data-tour="input-raster"]',
      },
    ],
  },
];
