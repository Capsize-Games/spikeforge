import type { TourLesson } from "./types";

/** Input-side lessons: spike encoding and datasets. */
export const INPUT_LESSONS: TourLesson[] = [
  {
    id: "encoding",
    name: "Spike Encoding",
    summary: "Turn images into spikes.",
    steps: [
      {
        title: "Pick a dataset",
        section: "Model & Data",
        body: "Choose which dataset to view and encode.",
        target: '[data-tour="dataset"]',
      },
      {
        title: "Change samples",
        section: "Model & Data",
        body: "Step through different examples with prev/next.",
        target: '[data-tour="sample-index"]',
      },
      {
        title: "Pick a coding",
        section: "Model & Data",
        body: "Choose how pixel brightness converts to spikes.",
        target: '[data-tour="coding"]',
      },
      {
        title: "Compare input and spikes",
        section: "Viewer",
        body: "See the image next to its spike frame and reconstruction.",
        target: '[data-tour="input-raster"]',
      },
      {
        title: "Encoding report",
        section: "Training & Analysis",
        body: "Click ↻ to check firing rate, sparsity, and reconstruction.",
        target: '[data-tour="encoding-report"]',
        absentNote: "Click ↻ on Encoding report.",
      },
    ],
  },
  {
    id: "datasets",
    name: "Datasets & Events",
    summary: "Image vs. event-camera datasets.",
    steps: [
      {
        title: "Select a dataset",
        section: "Model & Data",
        body: "Switch datasets here. Output classes update automatically.",
        target: '[data-tour="dataset"]',
      },
      {
        title: "Change samples",
        section: "Model & Data",
        body: "Prev/next updates the sample, spikes, and prediction together.",
        target: '[data-tour="sample-index"]',
      },
      {
        title: "Event view",
        section: "Viewer",
        body: "Event datasets show ON/OFF spikes directly instead of pixels.",
        target: '[data-tour="input-raster"]',
      },
    ],
  },
];
