import type { TourLesson } from "./types";

/** First-load orientation walkthrough (also replayable from the tour menu). */
export const WELCOME_LESSON: TourLesson = {
  id: "welcome",
  name: "Getting Started",
  summary: "Quick walkthrough of the dashboard.",
  steps: [
    {
      title: "Switch sections",
      section: "Sidebar",
      body:
        "Use the buttons on the left to switch between sections. " +
        "Your model stays active between tabs.",
      target: '[data-tour="nav-rail"]',
    },
    {
      title: "Load a model",
      section: "Hub",
      body:
        "Click \"load & test\" on any pretrained model to try it right away.",
      target: '[data-tour="hub"]',
    },
    {
      title: "Input and spikes",
      section: "Viewer",
      body:
        "Shows the image next to its spike frame. " +
        "Use the bottom bar to step through time or switch samples.",
      target: '[data-tour="input-raster"]',
    },
    {
      title: "Layer activity",
      section: "Viewer",
      body: "Shows when neurons fire across input, hidden, and output layers.",
      target: '[data-tour="network-activity"]',
    },
    {
      title: "Prediction",
      section: "Viewer",
      body: "Shows the model's guess and confidence for this sample.",
      target: '[data-tour="prediction"]',
    },
    {
      title: "Guided tours",
      section: "Top bar",
      body:
        "Replay tours here anytime, or open Learn on the left for " +
        "plain-English guides.",
      target: '[data-tour="tour-launcher"]',
    },
  ],
};
