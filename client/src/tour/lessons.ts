import { INPUT_LESSONS } from "./lessonsInput";
import { NETWORK_LESSONS } from "./lessonsNetwork";
import { WELCOME_LESSON } from "./lessonsWelcome";
import type { TourLesson } from "./types";

/** Every guided tour, in launcher order. */
export const LESSONS: TourLesson[] = [
  WELCOME_LESSON,
  ...INPUT_LESSONS,
  ...NETWORK_LESSONS,
];
